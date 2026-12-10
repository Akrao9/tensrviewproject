# evidence_status imports runs at module level

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`evidence_status` needs `runs.rows_not_newer_note`.

## Decision

It is imported at the top: runs.py imports the evidence modules only inside its functions, so the import makes no cycle.

## Consequences

A module-level import of an evidence module in runs.py would make a cycle.

## Where

- sdk/src/tensorquill/evidence_status.py
