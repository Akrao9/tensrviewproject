# A progress status is expected only where a server stores the run, or when one was named

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A missing status is the `no_status` reason (degraded) only when one is expected (`run_state`'s `status_expected`).

## Decision

`_build_evidence` expects a status for a directory of parts, one `.parquet` part, or a named `watchdog`; a local file or a list of records has no server to miss. `_per_rank_run_state` takes it from the evidence's `kind_checks` (`job_stalled` not `not_configured`); evidence without that key, as a server's report read by a watcher, expects one, as before.

## Consequences

A local file with no server is never called degraded for lacking a status.

## Where

- sdk/src/tensorquill/evidence_rank.py
- sdk/src/tensorquill/evidence_status.py
