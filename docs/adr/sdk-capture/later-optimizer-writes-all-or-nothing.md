# A cut in a later optimizer's post-step hook puts the ended step's record back as it was before that hook

Status: accepted. Dec 10, 2026.

## Context

An optimizer that steps after the lead ended the step (`opt1.step(); opt2.step()`) writes on that step's record from its post-step hook: its gradients under `step(closure)`, its update sizes merged into the update ring's row, the weight check made again in the gradient ring's row, the drift observation's row and sums, a snapshot after a load. An exception raised into the training thread there (a signal handler's) cut that sequence where it landed. On ec26a106 a cut after the update sizes were merged and before the weight check was made again wrote a record with the follower's `update_rms` and its parameters' `weight_norms` from before its step, so `weights_unchanged` named parameters the step had moved; with the drift observation on, the weight check without the observation; with an SGD lead and the step kept back, an `update_rms` key from the row as it was before the merge. No single statement writes all of those, so no reordering closes the window.

## Decision

Before the first of those writes, `_keep_late` copies the rows this call will write into spares on the device (one spare for each of the five rows it may keep, by role: the update row, the gradient row of the weight check, the gradient row read under `step(closure)`, the observation's row and its sums; each made the first time its row is kept and again only if the ring's rows change shape; one `_foreach_copy_`, no sync, no transfer) and keeps the host state by reference (each piece is replaced, never changed in place). An exception before the last write puts them back (`_put_late_back`), then takes the step in progress back as before. A `close()` a signal handler makes on the same thread inside those writes puts them back first (`_entered_inside_step_end`, from the session's `_late_kept`), so what it hands over is the record without the follower's part; if the handler then returns, what the hook goes on to do on the closed session is passed over, an error from the ring it wrote on being gone included. A `flush()` there does nothing, as a `flush()` inside a hand-over does: if the handler returns, the writes finish and the next flush writes the whole record, and if it raises, the record is put back. The outcome is the record without the follower's part, the one a cut before the hook gives: all of it cannot be had, since the reads were not made.

## Consequences

The record holds the follower's part whole or not at all. Without it, the record reads the follower's parameters as the lead's step left them, so `weights_unchanged` can name them, as with a cut in PyTorch's own code before the hook. A step of such an optimizer costs a device copy of each row it writes (the update row when updates are read, the gradient row on weight-check steps or under `step(closure)`, the observation's row and sums on observed steps), and none on a step that writes none. The update row's copy is the size of the merge `_read_late_updates` already makes. A handler's `flush()` there that returns no longer stops capture (on ec26a106 and fd88dc38 the hook went on writing on the ring the flush had emptied, raised IndexError and stopped capture); the flush it asked for waits for the next one, or for `close()`.

## Where

- sdk/src/tensorquill/capture.py (`Session._after_optimizer_step`, `_keep_late`, `_put_late_back`)
- sdk/tests/test_capture_interrupted_step.py (`test_a_cut_in_a_later_optimizers_step_leaves_the_ended_steps_record_whole_or_without_it`, `test_a_handler_that_closes_or_flushes_inside_a_later_optimizers_writes_hands_over_the_record_whole_or_without`)
