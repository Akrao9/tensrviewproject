# How a run the server let go of comes back, and what is remembered of it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The server lets go of idle settled runs and remembers their status. Provenance: lane FR-4, round 6.

## Decision

A beat for a rank of a run let go of brings the run back first, every rank it named with it, and again from what is remembered of it (pinned meanwhile) if a pass let it go while its attempt was placed (`told`). News of an attempt the store's order places before the one the rank settled with (a late row of an earlier attempt) is not a resume: that attempt does not own the rank, and the rank keeps its settled state and `last_step`; the order is the one the news placed its attempts in, read from the store before (`place`), and none is known for news that placed nothing. Runs that a folder's rows with nothing new made are not held, so never settled again, and are let go of once idle; one that came back since is the watchdog's again and let go when it settles. On let-go, the run's status as it was let go of with is what a look or a folder's rows are compared against from then; when nothing of it was held, what is remembered of it stays.

## Consequences

Late rows of an older attempt do not reopen a finished rank, and folder-made runs do not leak.

## Where

- server/src/ingest/heartbeat.rs
- server/src/ingest/let_go.rs
