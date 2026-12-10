# A step with a non-finite total gradient norm is no evidence of a stalled weight

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A non-finite total gradient norm is `non_finite`'s finding. A value the `grad_norm` column refuses (a bool, other text, a list, an integer too large for a float) is absent, as the column reads it (AQ5-D3, the author: "a top-level grad_norm that is not a number is absent in Python too").

## Decision

A step counts as stall evidence when its `grad_norm` is absent, uncarried by the column or finite, and the update was not skipped; a non-finite one is not evidence.

## Consequences

History: "as Rust reads it" referred to the Rust detectors, retired Nov 30, 2026; the column rule (`_wire_float`) stands.

## Where

- sdk/src/tensorquill/evidence_weights.py
