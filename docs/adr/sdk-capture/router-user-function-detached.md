# Router functions and logits are read under no_grad on detached tensors so the hook saves nothing for backward

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Under non-reentrant activation checkpointing, the recomputation (where this hook does not run) must save the same tensors as the forward, or `backward()` raises; non-reentrant checkpointing checks it.

## Decision

A user `indices=` function is called with grad off on a detached view of the output (`_detached`), so it builds no autograd graph and saves nothing for backward whether or not it detaches; the model's own output keeps its graph. One that raises, or returns what cannot be expert indices, refuses the router and never raises into training; it is checked from types and shapes only, its values counted into fixed slots of `counts` (`_count_width`) and judged in `flush` after the copy to the CPU made anyway. On the top-k-of-logits path the logits are detached before argmax/topk.

## Consequences

Stated in part in the Router docstring.

## Where

- sdk/src/tensorquill/capture_routers.py
