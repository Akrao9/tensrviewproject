# Router load is the always-on capture; layer statistics and gradient and weight norms are a debugging mode

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`CAPTURE_MODES` in capture_options.py holds two settings: "routers" (no layers, no grads, no weights) and "full" (layers "blocks", grads, weights).

## Decision

Router load is the always-on signal; layer statistics and gradient and weight norms are a debugging mode, as in Composer's ActivationMonitor, wandb.watch and Lightning's grad_norm.

## Consequences

sdk/README.md:28 and its Capture-mode decision section (decided Nov 13, 2026) carry the measurements behind it.

## Where

- sdk/src/tensorquill/capture_options.py
