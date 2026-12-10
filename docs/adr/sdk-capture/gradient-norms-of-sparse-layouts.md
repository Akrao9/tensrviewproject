# For compressed sparse layouts the norm is taken over the stored values

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

For CSR, CSC, BSR and BSC tensors the stored values are all of the tensor's values; COO tensors may hold duplicates until coalesced.

## Decision

Gradient and weight reads take `values()` of a compressed layout, and `coalesce().values()` of a COO one, before the norm.

## Consequences

Sparse gradients and weights get their true norm.

## Where

- sdk/src/tensorquill/capture.py
