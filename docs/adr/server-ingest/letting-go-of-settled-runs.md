# Settled runs are let go of, and brought back from what is remembered when a stream or folder needs them

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The server forgets settled runs to bound its memory (`let_go_runs`). Their status is on the store. Round 6 and round 7 of lane FR-4 set the rules below.

## Decision

Runs restored at start whose status is on the store are marked `statused`, so a folder's rows or a look recall them once forgotten. A settled run is let go of from the start, so a folder's rows read again before any look (an offset object behind what is stored) change nothing. Settled runs are sorted by written time with the newest last, so past `let_go_runs` the oldest are forgotten. A run is let go of only as its status was written (round 6): of a run settled now whose buffers are all idle once its status is made, what was written is handed to the letting go, which acts only if it is still so (`Watchdog::evict_many`); buffers are looked at after the status is made and before its data is added (`with_data`), so a part stored before the look is in what is written and one stored after needs rows told after, which change it. A stream is told to the watchdog at its opening whatever its run's history; a stream of a let-go run brings the run back first, with every rank it named, from what is remembered (`told`; nothing is read from the store). A refusal remembered for a let-go run is the same bytes sent again (a reader started again from an earlier offset): nothing new, it brings nothing back (round 7), and the rank buffer it made is let go at the next pass.

## Consequences

A forgotten run is never brought back by a replay of bytes already refused, and never let go while data arrived after its status was made.

## Where

- server/src/ingest/rows.rs
- server/src/ingest/statuses.rs
- server/src/ingest/stream.rs
