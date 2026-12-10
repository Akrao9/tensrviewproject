# Replica fingerprints are computed in float64 chunks, on the CPU for MPS, grouped by device and dtype for the fused norm

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`p.sum(dtype=float64)` on a bf16 tensor copies the whole tensor to float64 first. Apple MPS rejects float64. `torch._foreach_norm`'s fused CUDA kernel requires each call's list to share one device and dtype and be contiguous; with mixed dtypes it falls back to per-tensor `vector_norm`, which also copies bf16 tensors to float64 first. The projection also builds an int64 index chunk beside each float64 chunk.

## Decision

Sums run over chunks of `CHUNK` (2^24) elements, at most 128 MB extra memory; the projection uses `PROJECTION_CHUNK` (2^22), so its float64 and int64 chunks are 32 MB + 32 MB. On MPS each chunk moves to the CPU before widening. Norms are grouped by (device, dtype) for `_foreach_norm`. A complex tensor is read as its real pairs: its sum is that of its real and imaginary parts together, and its norm that of its real pairs, which is |z|'s.

## Consequences

Fingerprinting a large bf16 parameter never allocates a whole float64 copy, and works on MPS.

## Where

- sdk/src/tensorquill/distributed.py
