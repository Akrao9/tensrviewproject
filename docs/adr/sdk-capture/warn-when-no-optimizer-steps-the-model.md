# When stepping optimizers hold none of the model's parameters, say why instead of recording nothing

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

DeepSpeed's ZeRO optimizers and Megatron's mixed-precision optimizer step copies of the weights, so the optimizer that steps holds none of the model's parameters and no step would ever be counted. A session made before `to_empty` (a model built on meta) holds the meta parameters, which `to_empty` replaces with new ones; the optimizer, made after, steps the new ones (lane AD3).

## Decision

After `FOREIGN_STEPS_WARNING` (10) optimizer steps on other parameters, one warning says no step was recorded and suggests `auto_step=False` with `session.record_step(...)`/`session.step()`. When the first such optimizer holds parameters that replaced the model's since `init` (`_replaced_parameters`), the warning is given at the first step with that cause, instead of after ten with another. A step ended by `scaler.update()` with no optimizer of this model seen stepping is marked `no_optimizer` for update sizes: either an optimizer steps copies of the weights, or the scaler skipped the step and no optimizer stepped at all; `flush` tells which from the record's `step_skipped`.

## Consequences

The user learns why no steps appear, with the cause where it can be known.

## Where

- sdk/src/tensorquill/capture.py
