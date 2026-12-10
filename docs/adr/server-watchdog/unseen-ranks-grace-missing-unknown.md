# Expected ranks not seen: no alarm inside the grace, but the run is neither finished nor healthy

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Ranks of a job start a moment apart. Decided Nov 19, 2026: until then a rank that finished inside the grace finished a run whose other ranks had not connected yet, and a restarted server did not take it up.

## Decision

A rank is called missing only once the run has been seen for longer than the silence floor; inside that grace no missing rank is listed and no alarm is raised, but a run is not finished while an expected rank is unseen. The run state counts a rank below world_size that has not connected as unknown even inside the grace, so one connected rank of four never reads healthy, and adds the ranks a status counts but does not list (missing_ranks_omitted): every rank not seen below the larger of the world size and the highest rank plus one. Missing ranks are counted, and only the lowest LISTED_RANKS walked and listed, so the walk is bounded by the list's length and the ranks seen, and both readers walk at most MAX_RANKS ranks.

## Consequences

Stated in part in the module notes of watchdog.rs (opening section and The limit of ranks a run).

## Where

- server/src/watchdog/run_state.rs
- server/src/watchdog/status.rs
