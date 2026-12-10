# Under a loss scaler the lead reads only what it holds, and scaler.update() reads the rest, including a skipped step's gradients

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Under a loss scaler each optimizer's gradients are unscaled by `scaler.step` just before its own step. A step the scaler skipped never reaches the optimizer hooks; its gradients are still there, unscaled by `scaler.step`, Inf or NaN where they overflowed. In review of 175e54e2, an optimizer skipped two steps in a row was read at the lead's step, still scaled.

## Decision

With `_commit_on_update`, `_lead_reads` returns only the positions the lead holds; `scaler.update()` reads the rest (`_read_rest`), including those of an optimizer the scaler skipped while another stepped, as `scaler.step` left them, unscaled, so the record names the parameters that overflowed.

## Consequences

No gradient is read while still scaled.

## Where

- sdk/src/tensorquill/capture.py
