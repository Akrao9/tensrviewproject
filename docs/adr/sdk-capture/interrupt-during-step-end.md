# An exception raised into the training thread during a step's end takes the step back whole, and a hand-over to the writer is never left half done

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A signal handler's exception (sys.exit in a SIGTERM handler, Ctrl-C, an alarm's TimeoutError) can land anywhere in the end of a step or in a hand-over of the ring to the writer, and a handler can itself call flush() or close() there. `_take_back_step`, `_hand_over`, `_entered_inside_step_end` and `_mend_abandoned` set state back; `_from_signal_handler` tells a handler's exception from capture's own; `_stop` gives back the transfer of an item marked as not queued.

## Decision

`_commit` clears `_commit_cut` right after the step is counted: that store is the commit point, before which `_take_back_step` takes the step back and after which the step stands. When `_commit_abandoned` is set after that point, a flush() or close() inside this step's end took the step back (a handler that returned), so `_commit` mends (`_mend_abandoned`) and returns. In `_take_back_step`, after the host's plain stores, the device buffers are zeroed each on its own, so one that fails leaves the others zeroed; a buffer left unzeroed is said once, and its flag is already cleared, so it is not read for the next step. An exception from queuing the scalar-only records or from a flush that a signal handler raised is the job's own (an alarm's timeout), not a failure of the queuing or the flush: it is raised on (the hand-over sets the ring back, `_hand_over`), not turned into a stop. A hand-over that a handler's close() interrupted, going on over a closed session (`_queue_ended`), is passed over in `_flush` and `_enqueue` (after close() put the writer's end). A close() called from a signal handler in the middle of a step's end first takes that step back, or sets the hand-over under way back, before the ring is flushed (`_entered_inside_step_end`). During a hand-over `_freeze_scalars` makes a write to the newest step's row from another thread wait until the ring is handed over (`_wait_thawed`), because the hand-over copies that row and then drops or replaces it. On the pinned path `_enqueue_pending` marks an item queued before the put, so an exception raised into the thread just after the put (`_hand_over`) cannot leave a queued item marked as not queued, whose transfer `_stop` would then give back under the writer; `_enqueue` marks it back when the queue was full.

## Consequences

Reordering the commit point or the queued mark reopens a window where a cut step is half written or a queued buffer is freed under the writer.

## Where

- sdk/src/tensorquill/capture.py
