# Scalar-only records are never judged as training steps, yet are read and checked to be of the one run

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A scalar-only record (a value logged with an explicit step, `identity.is_scalar_record`) is no training step and no engine judges one (WAVE_AL_CONTRACT.md section 4.6, Q4 a). BUG-29: such records of another run in a file or list must be refused as `scalar_series` and the MCP series check them.

## Decision

`_build_evidence` judges the training records alone. A file's or list's scalar-only records are read too and set apart only once the records are known to be of one run, theirs included; only the judged rank's scalar-only records join that check, since another rank's are that rank's. A store's `scalars-*` objects are not read for it, because a store's rank folder is of one run. The watcher's `_Tail.poll` does not count a scalar-only line as news, since it changes no evidence. The Rerun export logs each scalar-only point under `/logged/<name>` at its step, after the training records', and it stands over a training record's value at that step (Q6 a), so that value is skipped.

## Consequences

The evidence is the training records'; scalar series still see every logged point.

## Where

- sdk/src/tensorquill/evidence_rank.py
- sdk/src/tensorquill/evidence_records.py
- sdk/src/tensorquill/evidence_rerun.py
