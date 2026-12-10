# A reconnecting rank is listed as stopped only when it was stopped before its stream dropped

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`_how_stopped` words why each rank of a `job_stalled` incident stopped. The server gives a severity to a `reconnecting` rank only when it was already stopped when its stream dropped (`rank_is_stopped`, evidence_liveness.py), and says what it was in `stopped_as`.

## Decision

The `reconnecting` branch says the rank was frozen or gone (`stopped_as` `unresponsive`) or silent, and that its connection dropped since it stopped and has not come back.

## Consequences

A reconnecting rank with no severity never reaches this sentence, so the wording does not cover a healthy rank reconnecting.

## Where

- sdk/src/tensorquill/evidence_summary.py
