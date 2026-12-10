# Under a loss scaler, scaler.update() ends the step only after an optimizer went through the scaler, and the scaler's verdict is kept on the device

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`scaler.update(new_scale)` called on its own only sets the scale. The scaler resets its per-optimizer found-inf state in `update()`.

## Decision

A step ends at `update()` only after an optimizer went through the scaler (or one of this model's stepped). `_record_scaler` reads, before `update()` resets them, whether any optimizer's gradients had an Inf or NaN this iteration (the scaler then skipped its step) and the scale used; both stay tensors on the device until the next flush, so no sync is added. With no optimizer through the scaler since its last update, nothing is recorded. With several optimizers through one scaler (wave AE, section 4) the count skipped is kept, each judged over all its devices as `scaler.step` judges it, on the device with `step_skipped`; with one optimizer nothing is added and records are as before. When `step()` is called by hand after an optimizer went through `scaler.step` (or `unscale_`) and before `scaler.update()`, the coming verdict is of the update this call ends (`_scaler_verdict_late`), read on the host from the scaler's own dict, as a stopped session reads it.

## Consequences

Skip verdicts are recorded without a GPU sync.

## Where

- sdk/src/tensorquill/capture.py
