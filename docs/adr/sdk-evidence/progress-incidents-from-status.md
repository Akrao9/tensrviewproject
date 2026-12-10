# Progress incidents from the status follow the server's watchdog rules

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Provenance: contract 3, lane W2. The server's `progress_incidents` is now in server/src/watchdog/run_state.rs.

## Decision

When no rank is stopped and none is missing, the status summary's cause is not progress (as when a rank whose capture stopped is beside an active one), and no progress incident is made, as the server's `progress_incidents` decides. A `rank_silent` incident lists the ranks that are not stopped, briefly (`other_ranks`), so a reader such as the trigger's stall episodes can tell that a rank which was silent has stepped on since. `LIVENESS_KINDS` (`rank_silent`, `job_stalled`) are in the order the server's `liveness_not_checked` reason names them (`run_state` in the server's watchdog).

## Consequences

The Python reader and the server give the same incidents and the same order.

## Where

- sdk/src/tensorquill/evidence_checks.py
- sdk/src/tensorquill/evidence_liveness.py
