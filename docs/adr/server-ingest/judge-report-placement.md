# How the judge intake places, compares and holds a rank's report

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The judge reads stored parts only. Rule I5b was set by the coordinator on Nov 30, 2026.

## Decision

A report ahead of the store is refused, and nothing is held or written; a report with no last step judged no step and is before every stored one, never ahead. An attempt the rank has no part of is placed before every attempt it has (`None` before `Some`): such a report is a judge's fault and never holds back one of a stored attempt. The report compared against is the one held in memory, or, with nothing held (before the first status pass after a start, a run let go of, the status file off), the report the store holds. A run let go of comes back, its status written again with this report; one this server has no status of is not held. A cross-rank call for a run ID no run can have is refused as no part stored, before the store is touched. A current report is recorded under the teller's read lock, so a pass that lets the run go is before or after it, never between.

## Consequences

Judge reports never get ahead of the store or race a let-go pass.

## Where

- server/src/ingest/judge_intake.rs
