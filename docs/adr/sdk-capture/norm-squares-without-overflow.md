# Norm squares are summed as a scaled mantissa and a power-of-two exponent, with exact scaling and no frexp on float32

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`_add_square` keeps `[s, e]` standing for `s * 4**e` (BUG-04 in its docstring). PyTorch 2.6 has no `frexp` on MPS.

## Decision

A float32-or-narrower tensor (or an integer) fits float32's range and needs one split: above 2**60 it is scaled by 2**-66 (exact) with exponent 66; below 2**-60 by 2**100 (exact) with exponent -100, so a tiny norm's square does not underflow to 0 (AUDIT B-18); else as it is. No frexp and no log. When the two terms are combined, the larger exponent is taken (a zero has none) and the other term scaled down to it; a zero or a non-finite value is left as it is, since scaling it could make 0 * inf, a NaN.

## Consequences

Sums are exact relative to float32 squares, and tiny and huge norms stay finite and non-zero.

## Where

- sdk/src/tensorquill/capture_stats.py
