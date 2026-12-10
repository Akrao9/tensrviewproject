# A rank's progress is the owner attempt's highest kept step; scalar-only rows are never progress

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

RS05. Until Nov 19, 2026 the last attempt of a batch to keep rows was taken as the rank's.

## Decision

Rows of any other attempt are stored and counted, never progress. Scalar-only rows never meet the step watermark and are never progress: not the rank's `last_step`, not the step given to the watchdog, never in a part.

## Consequences

Late rows of an earlier attempt and logged scalars cannot move a rank's progress.

## Where

- server/src/ingest/accept.rs
