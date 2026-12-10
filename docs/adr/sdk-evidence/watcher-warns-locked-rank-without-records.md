# A watcher locked onto a rank with no records says so once for each set of ranks seen

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Nothing is written for the rank a watcher locked onto until it has a record. Until DET-12 (Nov 19, 2026) it wrote nothing and said nothing.

## Decision

When the locked rank has no record while others do, a warning names the ranks present and how to choose another, once for each set of ranks seen (`told_absent`).

## Consequences

The user learns why no evidence appears without a warning at every poll.

## Where

- sdk/src/tensorquill/evidence_watch.py
