# The Accelerate watch logs a step's loss as a running 0-dim sum on every backward that returned, with no optimizer hook

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Accelerate's `backward` is the one place a custom loop's loss passes. Wrapping `AcceleratedOptimizer.step` to find the step end would not work: a learning-rate scheduler replaces `step` on the optimizer instance. Under DeepSpeed, `Accelerator.backward` also steps the optimizer at the end of an accumulation (`DeepSpeedEngineWrapper.backward` calls `engine.step()`), so a backward can end a step itself. AUDIT B-10: `Watch._add_loss` added a step's microbatch losses as given, so a one-element (not 0-dim) loss on the CPU and one on another device raised out of `Accelerator.backward` (tests/test_accelerator.py, run on MPS).

## Decision

Each loss is detached and reshaped to 0-dim, so it adds across the CPU and a device with no sync, and divided by the accumulation steps as `Accelerator.backward` scales it. A loss counts only once its backward has returned: one whose backward raises (a loss with no gradient, an out-of-memory error a loop catches) is not added. The session step each watch was at is read before the backward. The loss is logged on every backward as the sum so far, and the last value logged in a step is the one kept, so no optimizer hook is needed; the sum starts again once the session has moved to a new step, which also holds when a GradScaler skipped the update. When the step ended inside the backward (DeepSpeed), the loss is that step's, the newest, and is added to what its earlier microbatches logged there (`_add_to_newest`).

## Consequences

No GPU sync is added. Every loss passed to any `Accelerator.backward` counts, so two models trained through Accelerate in one process need `loss_name=None` and a manual `session.log`. Held by tests/test_accelerator.py (AUDIT B-10, a scheduler replacing step) and tests/test_framework_adapters_real.py (a backward that steps).

## Where

- sdk/src/tensorquill/accelerator.py
