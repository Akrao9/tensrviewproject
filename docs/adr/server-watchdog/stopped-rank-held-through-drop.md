# A rank already stopped when its stream drops is judged as it read at the drop, and stays stopped while it reconnects

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Wave AH, P1-1 (decided Nov 22, 2026). A healthy rank that was killed has an old last batch and stale beats within seconds, so judging it later than the drop would call it stopped; and until Nov 22, 2026 every reconnecting rank was counted active in the summary.

## Decision

`Watchdog::stream_closed` reads the rank's state (`before`) while its stream is still open, before changing the stream, so the verdict is as of the drop and never later. A rank already stopped keeps that stall (`held`) through the drop. In `run_status` a reconnecting rank holding a stall is counted stopped, not active.

## Consequences

A run whose one critical rank was just killed no longer reads active with no incident. The module notes of watchdog.rs (A stopped rank whose stream drops) state the rule; this record holds the ordering in `stream_closed` and the counting in `run_status`.

## Where

- server/src/watchdog.rs
- server/src/watchdog/status.rs
