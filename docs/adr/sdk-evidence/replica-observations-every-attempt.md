# Replica observations are read from every record as written, and a later attempt under one launch is set aside

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The ranks' replica observations (SDK-22). A rank's later attempt under one launch reads the launch an earlier start left in the store (contract 2). The rollback of attempts would hide such rows.

## Decision

The replica comparison is fed every record as written, in attempt order, not only the records that count. A rank's later attempt under one launch is set aside and never paired with that start's rows (`keeps`, `aside`). One rank's records compare with no other rank, so they raise nothing in `build_evidence`, and the kind's entry says which ranks were not in the records read; gathered spreads are judged as before.

## Consequences

Rows of a restarted rank are never compared with another start's.

## Where

- sdk/src/tensorquill/evidence_rank.py
- sdk/src/tensorquill/evidence_replica.py
