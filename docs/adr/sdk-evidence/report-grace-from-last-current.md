# The report grace is counted from the last look that found the report current

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A part is stored first and reported on a moment later, so a report that is missing, behind or unreadable is normal for that moment.

## Decision

The wait (`report_grace`) is counted from the last look that found the report current, not from the newest part. A watcher that has not seen a current report yet does not wait at all.

## Consequences

A report that never catches up cannot hide behind the parts that keep arriving.

## Where

- sdk/src/tensorquill/evidence_watch.py
