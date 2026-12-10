# Under a GradScaler the scaler's update ends the step, an interrupted update takes nothing back, and a late verdict never says the scaler applied a caller's skip

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

With a GradScaler, `scaler.update()` runs once per iteration whether or not the optimizer stepped; a step the scaler skips never reaches the optimizer hooks. Under `auto_step=False`, `session.step()` can end a step while the scaler still holds an optimizer's state that its `update()` has not read yet.

## Decision

With a scaler (and `auto_step`), `scaler.update()` ends the TensorQuill step (`_commit_on_update`); the optimizer hooks still read gradients. Without that, a step the scaler skipped would never be counted. The wrapper takes nothing back before `_scaler_after_update` begins, since until then the step has not ended: an exception out of the scaler's own update (the job's call, or a signal handler's while it runs) leaves the step's values pending, and the job's next `scaler.update()` ends the step with them (`_take_back_step`); what `_scaler_before_update` read is read again then. A cut once the scaler's update has returned, in `_scaler_after_update` or between two sessions' ends of the step, takes the step back. When `session.step()` has already ended the step of an update (`_scaler_verdict_late`), the verdict `update()` gives next is of an update already ended (`_record_scaler`): it is kept under `_SCALER_LATE` beside the verdict, is not this record's update, never makes the record say the scaler applied a caller's skip (`scaler_applied`), and is never written to a record.

## Consequences

A known case is not told apart: a signal whose handler raises as the scaler's update returns, before the result is kept. The job sees the scaler's update raise after it had run, and the step's values stay pending as for the job's own exception.

## Where

- sdk/src/tensorquill/capture.py
