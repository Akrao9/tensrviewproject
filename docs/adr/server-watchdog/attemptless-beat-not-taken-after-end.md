# A folder beat that names no attempt is never taken for a rank that has ended

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Round 7 of lane FR-4, the coordinator's decision. A rank has ended when closed by its end marker, ended by a stop notice, or its stream dropped after declaring its end. A beat naming no attempt cannot say which session it is.

## Decision

`Watchdog::folder_beat` returns false, taking nothing, for a beat with no attempt when the rank has an `ended`: nothing of a settled rank moves back for it.

## Consequences

The same rule is stated for a let-go run in `LetGo::beat_unchanged` (server/src/watchdog/let_go.rs) and held by server/tests/end_and_beat/beat_file.rs `a_beat_naming_no_attempt_is_not_taken_for_a_held_rank_that_ended`.

## Where

- server/src/watchdog.rs
