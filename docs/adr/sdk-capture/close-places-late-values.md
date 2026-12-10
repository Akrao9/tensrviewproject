# At close, values that came after the last step go on that step, and scalar-only records left over go in a block with no steps

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A loop can log after `optimizer.step()`, a Hugging Face Trainer loads the best model after the last step (`load_best_model_at_end`), and scalar-only records are normally carried by the next block of steps.

## Decision

In close(), what was logged after the last step ended goes on that step (`_attach_pending`, by `log`'s rule), and a checkpoint load after the last step goes on that step (`_attach_pending_load`). Then the ring is flushed, and scalar-only records that no block of step records was left to carry (no step since the last flush, or none at all) are queued in a block with no steps (`_put_scalar_records`, `_decode`).

## Consequences

No value logged before close() is lost for want of a following step, unless no step is in memory to take it (then it is said to be left out).

## Where

- sdk/src/tensorquill/capture.py
