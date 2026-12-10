# Each optimizer that does not end the step reads the gradients it holds at its own step

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Since Dec 5, 2026 gradients are not read only where the step ends: a parameter only another optimizer steps may have its gradient made after that read and cleared before the next (a GAN's generator after its critic).

## Decision

When the lead steps, the optimizers that stepped since its last step are kept (`_others_at_lead`) before the set is cleared, because the lead's read leaves out what only they hold, which each reads at its own step (`_lead_reads`, `_read_own_grads`). A read made by hand with `record_grads()` (before clipping, say) is the step's: a later optimizer's own read only fills what it did not find. At commit, an optimizer's own read (`_grads_partial`) counts as the step's gradient read too.

## Consequences

Every parameter's norm is read on the gradient its own optimizer stepped on.

## Where

- sdk/src/tensorquill/capture.py
