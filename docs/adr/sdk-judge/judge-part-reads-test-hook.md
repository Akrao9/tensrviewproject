# The judge records each part it reads for tests, in memory and in a file named by an environment variable

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Tests need to count the parts the judge reads, including for a `serve` command running in another process (`sdk/tests/_judge_harness.py`).

## Decision

`PART_READS`, when a list, gets one entry per part read; when `TENSORQUILL_JUDGE_READS` (`PART_READS_ENV`) names a file, one JSON line per part is appended there.

## Consequences

Product code carries a small hook that is inert unless a test sets it.

## Where

- sdk/src/tensorquill/judge.py
