# From W&B only the run ID is read, once; never wandb.run.step

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`wandb.run.step` is a round trip to the W&B background process and raises in shared-mode runs.

## Decision

The tracker lookup reads `wandb.run.id` once and nothing else.

## Consequences

No step is taken from W&B.

## Where

- sdk/src/tensorquill/tracker.py
