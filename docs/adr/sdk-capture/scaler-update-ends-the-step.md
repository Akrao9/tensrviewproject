# Under a loss scaler, scaler.update() ends the step only after an optimizer went through the scaler, and the scaler's verdict is kept on the device

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted. Its last rule was replaced on Dec 14, 2026.

## Context

`scaler.update(new_scale)` called on its own only sets the scale. The scaler resets its per-optimizer found-inf state in `update()`.

## Decision

A step ends at `update()` only after an optimizer went through the scaler (or one of this model's stepped). `_record_scaler` reads, before `update()` resets them, whether any optimizer's gradients had an Inf or NaN this iteration (the scaler then skipped its step) and the scale used; both stay tensors on the device until the next flush, so no sync is added. With no optimizer through the scaler since its last update, nothing is recorded. With several optimizers through one scaler (wave AE, section 4) the count skipped is kept, each judged over all its devices as `scaler.step` judges it, on the device with `step_skipped`; with one optimizer nothing is added and records are as before. When `step()` is called by hand after an optimizer went through `scaler.step` and before `scaler.update()`, the verdict is of the update this call ends and is read then, as device tensors like the read at `update()`, once for each optimizer (`_record_scaler(manual=True)`); an optimizer that only went through `unscale_` has not stepped and is not read. Until Dec 14, 2026 that call only noted on the host that a verdict was coming, and `update()` read it for the next record.

## Consequences

Skip verdicts are recorded without a GPU sync.

## Where

- sdk/src/tensorquill/capture.py
