# Accelerate's clip_grad_norm_ norm is recorded once on every Accelerate version, and never for a bare tensor

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Accelerate up to 1.15 clips through `torch.nn.utils.clip_grad_norm_`, which TensorQuill already wraps; 1.16 (1.16.0.dev0) stopped doing so. Unlike torch's, Accelerate's `clip_grad_norm_` (1.15 and 1.16.0.dev0) iterates a single tensor into its rows, which have no gradients, and returns 0.

## Decision

A bare tensor is passed through unrecorded, since recording 0 would be a false norm. Otherwise the session's clip-call count is read before the call, and the returned norm is recorded only when torch's wrapper did not record it during the call (the count did not move).

## Consequences

The norm is recorded exactly once on 1.15 and on 1.16; a user clipping a single tensor must pass a list (`[weight]`) to have it recorded (RUN_ON_YOUR_JOB.md says so).

## Where

- sdk/src/tensorquill/accelerator.py
