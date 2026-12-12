# The watcher hands its records to _build_evidence as already identity-checked

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Every record read is checked for a valid identity (`identity.check`). The watcher's `_Tail` checks each record as it reads it.

## Decision

`watch` calls `_build_evidence(..., identity_checked=True)`, so the records are not checked a second time.

Since Dec 11, 2026 the watcher's judge is fed through `RankJudge.feed` (`_Incremental.judge_tail`), which checks the identity of each record it is handed once more: the new records of an ordinary append (one check a new record), and every record of the tail when the rank is judged again from the start. `_build_evidence` is then handed the judge and reads no record. A watcher given `attempt_order`, and one with `_INCREMENTAL_WATCH` off, still hand the records to `_build_evidence` as checked.

## Consequences

Records reaching `_build_evidence` from the watcher by another path than `_Tail` would need the check again.

## Where

- sdk/src/tensorquill/evidence_watch.py
