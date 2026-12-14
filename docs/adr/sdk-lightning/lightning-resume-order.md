# Lightning capture starts after checkpoint restoration

Accepted Dec 10, 2026. Amended Dec 14, 2026 for strategies that restore after setup.

## Context

The default strategy calls `on_load_checkpoint` before `on_fit_start` and restores loop progress later.
FSDP, DeepSpeed and model parallel call both restoration steps after `on_fit_start`. Opening a session too
early numbered resumed steps from zero and left the load manifest pending even with an explicit step.

## Decision

`on_load_checkpoint` compares the checkpoint's `state_dict` with the module and keeps the resulting manifest
and checkpoint step. When `strategy.restore_checkpoint_after_setup` is true, wait for `on_train_start`
to open the session. Otherwise open it at `on_fit_start`. Both paths default to the larger of the trainer's
global step and the loaded step. An explicit `start_step` overrides the numbering only. Clear pending
state at fit end or on exception, even if training never starts.

## Consequences

The first resumed record carries the load exactly once. With late restoration the initial sanity validation
precedes capture, and a fit already at its step limit can finish without opening a session.

## Where

- sdk/src/tensorquill/lightning.py
- sdk/tests/test_lightning.py
