# A rank not yet seen is called missing only after the grace, but the run is not finished while it is unseen (RS02)

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Ranks of one job start a moment apart, so a rank that has not connected in the first seconds is not yet a fault. Bug RS02 (fixed in lane U6, Nov 19, 2026): until then a run whose connected ranks finished inside the grace read `finished` although an expected rank had never connected, and a restarted server did not take it up.

## Decision

Inside the grace (the run seen for no longer than the silence floor) no expected rank is called missing and no alarm is raised for it, but the run is not finished while an expected rank has not been seen: it reads `active`. Example held by the tests: a world of two, rank 0 runs and closes cleanly inside the grace, rank 1 has not connected; the run is `active` with no missing rank and no incident, and after the grace rank 1 is missing and the run `degraded`.

## Consequences

A run is never reported finished while part of its world was never seen. History: until Nov 19, 2026 this case read "finished". The comment at tests.rs read: "Rank 2 is not missing yet (inside the grace), and the run has not finished without it (until Nov 19, 2026 this read "finished": RS02)."

## Where

- server/src/watchdog/tests.rs
