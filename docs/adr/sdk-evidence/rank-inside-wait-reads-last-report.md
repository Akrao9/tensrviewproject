# A rank inside its wait reads as its last current report, with the steps stored since beside it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A rank inside its wait (REPORT_GRACE_SECONDS) is a moment between a part and its report, as the single-rank watcher treats it.

## Decision

It alone does not cause a write; in a write that another rank or the status causes, it reads as its last current report, as the single-rank watcher writes from its last current report. Since lane AD1 the steps stored since are said beside it (`freshness`), and the key compared is the same.

## Consequences

History: before Nov 18, 2026 such a rank was written as not judged for that moment.

## Where

- sdk/src/tensorquill/evidence_all_ranks.py
