# Evaluation metrics are recorded explicitly at on_evaluate, at the session's own step, without the Trainer's bookkeeping keys

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The Trainer logs evaluation metrics through `on_log` just before `on_evaluate`, which a W&B logger the mirror watches also sees. `Trainer.evaluate` adds `speed_metrics` (`_runtime`, `_samples_per_second`, `_steps_per_second`, `_tokens_per_second`) and the model's preparation time under the metric prefix, and `Trainer.log` writes `epoch` into the same dictionary. With no step in memory (`eval_on_start`'s baseline, or an evaluation after a `flush()` with no step since) a value would be left out (`Session._no_step_for`).

## Decision

Metrics are recorded in `on_evaluate`, explicitly, so they win over the mirrored copy, under the "eval" phase so they land on the step the evaluation followed (set again on each `on_evaluate`, since several datasets each end with their own). With no step in memory they are logged with an explicit step as a scalar-only record (WAVE_AL_CONTRACT.md section Q5): `_suggested_step`, the step training starts at (`state.global_step` for a baseline, since `start_step` is `global_step` at `on_train_begin`, also on a resume), else the last step that ended (`state.global_step - 1`), since both count optimizer steps; `state` itself is not read. The bookkeeping keys in `_BOOKKEEPING` and `epoch` are left out.

## Consequences

Evaluation values are never lost for want of a step and are not doubled by the mirror.

## Where

- sdk/src/tensorquill/huggingface.py
