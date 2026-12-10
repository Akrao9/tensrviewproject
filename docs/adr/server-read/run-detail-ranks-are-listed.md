# In a run's detail, `ranks` is the lowest ranks, not a count

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

In the listing (section 2.2) `ranks` is a count.

## Decision

GET /v1/runs/{run_id} gives `ranks` as the lowest ranks themselves and `ranks_omitted` counting the others, so the listing's count is left out: it is the array's length plus `ranks_omitted`.

## Consequences

One key has two shapes across the two bodies.

## Where

- server/src/read/bodies.rs
