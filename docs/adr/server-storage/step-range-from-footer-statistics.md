# The step range comes from footer statistics, without page indexes, falling back to the column

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Loading page indexes after a suffix read sliced the wrong bytes before parquet 60.0 (arrow-rs#11207, fixed by #11208); the pinned 60.2.0 has the fix.

## Decision

The footer is read with the default PageIndexPolicy::Skip: the row-group statistics hold the step range, so the page indexes, stored before the footer, are never fetched. A row group with no statistics, or none for the column (all values null, which no writer makes for a step), has its values read.

## Consequences

One suffix read per part in the usual case.

## Where

- server/src/storage/footer.rs
