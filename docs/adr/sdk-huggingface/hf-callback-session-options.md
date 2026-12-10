# The Hugging Face callback leaves the run ID to init and takes the scaler from AcceleratedOptimizer

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

With several ranks each must take the same run ID. Accelerate's `AcceleratedOptimizer` keeps the `GradScaler` it steps and updates.

## Decision

`on_train_begin` passes `run_id` (one given here included) to `init` to resolve: rank 0's goes to every rank through the process group's store, so every rank takes the same path whatever it was given. The scaler is read from `optimizer.scaler` and given to `init` when not set.

## Consequences

Every rank records under one run ID; AMP steps are seen through the right scaler.

## Where

- sdk/src/tensorquill/huggingface.py
