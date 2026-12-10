# Step cadences fire on the every-th, 2*every-th, ... step, counting from 1

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lightning and wandb count logging cadences from 1.

## Decision

`_cadence(every)` is true when `every > 0` and `(_steps_committed + 1) % every == 0`, so the first step that fires is step number `every`, not step 0.

## Consequences

Matches the cadence users know from Lightning and wandb; counting from 0 would move every check by one step.

## Where

- sdk/src/tensorquill/capture.py
