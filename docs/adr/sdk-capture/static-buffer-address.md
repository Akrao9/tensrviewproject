# Hook buffers are marked with a static address for Inductor

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

In-place hook writes turn CUDA graphs off under `mode="reduce-overhead"` unless Inductor knows the address never changes.

## Decision

`torch._dynamo.mark_static_address(buf)` is called; it is private API, so a failure is passed over (best effort).

## Consequences

CUDA graphs stay on where the API is there.

## Where

- sdk/src/tensorquill/capture_stats.py
