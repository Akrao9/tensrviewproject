# The head numbers reduce each vocabulary chunk in float32 and add chunks in float64, detecting overflow from one value per position

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Per-element float64 sums cost as much as the two GEMMs (the FP32 and BF16 passes) on CPU. A float64 squared norm of finite float32 values cannot overflow.

## Decision

Each sum is one pass, reduced in float32 within the chunk and added across chunks in the float64 accumulator. A squared norm that is not finite therefore marks a row of `d`, or of `zb - zf`, holding an Inf or a NaN: with finite FP32 logits, a difference that overflowed, or a BF16 pass that is not finite. That is read from one value per position, so the chunk is not passed over again, with one sync for both checks; only those rows are computed again.

## Consequences

Only rows found non-finite are computed again.

## Where

- sdk/src/tensorquill/probe.py
