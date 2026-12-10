# A bare expert count is read with int(), a Router's numbers with operator.index, never a bool

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`_check_router` checks routers given by hand before anything is made.

## Decision

A bare count is read with `int()` as before (a NumPy integer, 8.0, "8" are taken), a fraction refused; a `Router`'s n_experts and top_k are used as given, so they must be integers themselves (a NumPy integer is one). A bool is never taken.

## Consequences

Keeps the earlier acceptance of bare counts while Router fields stay strict.

## Where

- sdk/src/tensorquill/capture_routers.py
