# Under a GradScaler the scaler's update ends the step, an interrupted update takes nothing back, and a verdict read at session.step() is read once

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted. Its last rule was replaced on Dec 14, 2026.

## Context

With a GradScaler, `scaler.update()` runs once per iteration whether or not the optimizer stepped; a step the scaler skips never reaches the optimizer hooks. Under `auto_step=False`, `session.step()` can end a step while the scaler still holds an optimizer's state that its `update()` has not read yet.

## Decision

With a scaler (and `auto_step`), `scaler.update()` ends the TensorQuill step (`_commit_on_update`); the optimizer hooks still read gradients. Without that, a step the scaler skipped would never be counted. The wrapper takes nothing back before `_scaler_after_update` begins, since until then the step has not ended: an exception out of the scaler's own update (the job's call, or a signal handler's while it runs) leaves the step's values pending, and the job's next `scaler.update()` ends the step with them (`_take_back_step`); what `_scaler_before_update` read is read again then. A cut once the scaler's update has returned, in `_scaler_after_update` or between two sessions' ends of the step, takes the step back. Under `auto_step=False`, `scaler.step(optimizer)` has stored the optimizer's verdict when it returns, so `session.step()` reads it then (`_record_scaler(manual=True)`, only for an optimizer whose stage is stepped; `unscale_` alone is no step) and the record of that step holds the skip, the scale and, for a caller's skip of an update the scaler applied, `scaler_applied`. A verdict is read once: the optimizers read are remembered (`_consumed_verdicts`) until `scaler.update()` resets the scaler's state, so the `update()` that follows adds nothing to the next record, and a step taken back before its commit gives its verdict back (`_consumed_now`, `_given_back`) for a `session.step()` called again before `scaler.update()`; `update()` lets it go otherwise, and a cut after the commit gives nothing back, the verdict being on the record that was kept. Until Dec 14, 2026 the verdict was read only at `update()`, one record late when `session.step()` came first, and such a late verdict never gave `scaler_applied`.

## Consequences

A known case is not told apart: a signal whose handler raises as the scaler's update returns, before the result is kept. The job sees the scaler's update raise after it had run, and the step's values stay pending as for the job's own exception.

## Where

- sdk/src/tensorquill/capture.py
