# The Lightning callback reads the logger's run ID on rank 0 only and lets init share it, with no collective in the callback

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

MLFlowLogger creates its run on rank 0 only, so the logger's run is known on rank 0 alone.

## Decision

On rank 0, with no run_id given, on_fit_start reads the run ID from the trainer's logger. `init` gives every rank rank 0's run ID through the process group's store, so the other ranks pass what they were given (nothing). Every rank takes the same path and the callback runs no collective of its own.

## Consequences

Rank 0 alone reads the logger; every rank takes the same path through the callback, which runs no collective.

## Where

- sdk/src/tensorquill/lightning.py
