# A watcher waits 30 s for the server's report to cover the newest part before working the incidents out itself

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Measured with 64 ranks on an 8-core laptop: the report followed a part by 0.1 ms at the median and 77 ms at worst, and by 6 to 7 s while all 64 ranks were rebuilt from 10,000 stored steps after a restart or a new attempt.

## Decision

`REPORT_GRACE_SECONDS = 30.0`.

## Consequences

The rebuild grows with the run, so raise it for runs of 50,000 steps or more.

## Where

- sdk/src/tensorquill/evidence_status.py
