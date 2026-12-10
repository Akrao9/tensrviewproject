# An exception raised into the training thread during a step's end takes the step back whole

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A signal handler's exception (`sys.exit` in a SIGTERM handler, Ctrl-C) can cut a step's end short in the optimizer hook, `scaler.update()` or `step()`; a handler's `flush()` or `close()` can run inside the step's end.

## Decision

From the store of `_commit_cut` to its reset the step is not committed and an exception takes it back whole (`_take_back_step`, called by the hooks and `step()` that end a step). The mark is stored before the row is read and before anything is written to a ring row, and the row is read again after it: a handler's `flush()` that ran before the store found no step to take back and emptied the ring, so the row the mark holds may be stale; one that ran after it took the step back (`_entered_inside_step_end`). A step a raising handler's flush() or close() took back is mended at the next commit (`_mend_abandoned`). A full ring left unwritten by an exception after its last step was recorded and before its flush, or one that cut the flush short (`_hand_over`), is written before a row past the ring's end is used.

## Consequences

No half-committed step and no write past the ring's end.

## Where

- sdk/src/tensorquill/capture.py
