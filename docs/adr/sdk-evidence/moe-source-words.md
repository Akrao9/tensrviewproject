# moe_source: a reader says "dispatched" only when the point says so

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Rules contract part 7. `moe_source` says how each router's counts reached the capture (`form`) and where in the model they were taken (`point`).

## Decision

The words for the counts are "the assignments the router asked for", "the dispatched assignments", or, for unknown, "the assignments the model gave; whether a capacity limit was applied before this point is not known". "Dispatched" is said only when `point` says so.

## Consequences

No reader claims capacity-limited counts without evidence.

## Where

- sdk/src/tensorquill/evidence_moe.py
