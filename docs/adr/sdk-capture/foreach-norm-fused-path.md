# `torch._foreach_norm` is used where it works, falling back to vector_norm

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`torch._foreach_norm` is private (clip_grad_norm_ uses it).

## Decision

One list given to it must share a device and dtype and be contiguous to stay on the fused path; a RuntimeError or TypeError falls back to one `vector_norm` per tensor.

## Consequences

Where the private function is missing or refuses the list, the norms are still computed, one call per tensor.

## Where

- sdk/src/tensorquill/capture_stats.py
