# A CPU tensor is cloned, not `.cpu()`-ed, when a block moves to the host

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`.cpu()` on a CPU tensor returns a view that aliases the caller's ring buffer, which the next step overwrites.

## Decision

`_cpu_copy` clones on CPU and calls `.cpu()` otherwise.

## Consequences

Records on a CPU session are not overwritten by later steps.

## Where

- sdk/src/tensorquill/capture_transfer.py
