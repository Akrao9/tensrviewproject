# Apple MPS has no float64: exact comparisons, widening and float64 buffers avoid it there

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Apple MPS rejects float64 allocations.

## Decision

Exact (float64) weight comparison is off for MPS devices; norms are moved to `current`'s device before being widened; Adam bias corrections use float64 as PyTorch works them out except on MPS; float64 replica spread buffers are kept on the CPU when the device is MPS.

## Consequences

MPS runs work, with weight comparisons there marked not exact.

## Where

- sdk/src/tensorquill/capture.py
