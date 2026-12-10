# evidence imports runs at its top; runs imports evidence only inside functions

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`evidence.py` imports `rows_not_newer_note` from `runs` at module level.

## Decision

`runs.py` and its `runs_*` modules import from `evidence` only inside their functions, so this import makes no cycle.

## Consequences

A top-level `from .evidence import` added to a runs module would create an import cycle.

## Where

- sdk/src/tensorquill/evidence.py
