# A failure to share the run ID through the store only warns

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Capture never raises into training (the capture path's rules in CLAUDE.md).

## Decision

When rank 0 cannot publish its run ID, it says so with a warning naming the remedy (the same run_id= on every rank) and goes on.

## Consequences

The other ranks write under IDs of their own once their wait runs out.

## Where

- sdk/src/tensorquill/tracker.py
