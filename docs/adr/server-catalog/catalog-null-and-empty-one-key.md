# In a run's counts, a missing value and the empty string are one key whose counts are added

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Per-run grouped counts are read from SQL where the group value may be NULL or the empty string.

## Decision

Both map to the empty string, and the counts of the two groups are added together, not the one read last kept.

## Consequences

A NULL group never hides an empty-string group or the reverse.

## Where

- server/src/catalog/read.rs
