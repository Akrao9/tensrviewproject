# The ranks' replica observations are compared from every rank's records as written

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

SDK-22. `combine_rank_evidence` takes `replica_records`, every rank's records as written, not one rank's resolved records (its docstring in evidence_all_ranks.py).

## Decision

`_open_local_all_ranks` passes every rank's records, each rank's in its own order and a rank of several files in its attempts' order, as `replica_records`.

## Consequences

The cross-rank replica comparison sees the observations of every attempt, not only those the step resolution keeps.

## Where

- sdk/src/tensorquill/compare.py
