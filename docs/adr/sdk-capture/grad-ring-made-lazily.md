# The gradient ring is reached through _grad_ring(), which makes it on first need in the router-only mode

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

In the router-only mode the gradient ring is made only once it is needed (SDK-01's second half).

## Decision

Code that writes the gradient ring calls `_grad_ring()` rather than indexing `_ring_grad`.

## Consequences

Indexing `_ring_grad` directly would raise where the ring has not been made yet.

## Where

- sdk/src/tensorquill/capture.py
