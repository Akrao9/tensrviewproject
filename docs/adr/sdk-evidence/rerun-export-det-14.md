# The Rerun export always releases its recording and writes a table for every step

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

DET-14, Nov 19, 2026.

## Decision

`export_rerun` lets go of the recording however it ends (try/finally): a failure part way must not leave the process's recording open on a half-written file. Every step gets its expert-load table, the first among them, so a one-step recording has its table too. The tables read one lookup of the samples, made there (lane AD11).

## Consequences

Held by sdk/tests/test_rerun_export.py.

## Where

- sdk/src/tensorquill/evidence_rerun.py
