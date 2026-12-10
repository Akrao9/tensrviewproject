# The server reads a status's incidents exactly as Python's detect_watchdog_incidents does, Python being the reference

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The server's `incidents()` (run_state.rs) and Python's `detect_watchdog_incidents` both turn a watchdog status into `job_stalled` or `rank_silent` incidents with an assessment, `lost_ranks`, `other_ranks` and `stuck_at`. Python's `stuck_at` is the reference for where a stopped rank's main thread was, and `sdk/tests/test_watchdog.py` holds the same cases as the Rust tests (`test_a_lost_rank_labels_the_stall_when_it_explains_it` is the twin of `a_lost_rank_labels_the_stall_when_it_explains_it`).

## Decision

The Rust tests repeat Python's cases and expect Python's answers. A lost rank labels the stall `lost_connection` when it explains it: one rank killed and the others blocked in a collective waiting for it means the job stopped, and the lost rank is the cause (`job_stalled`, `lost_connection`, `lost_ranks` [1]). When a lost rank sits beside a silent one while another rank steps, the silent rank is not waiting for the lost one, so the assessment is `suspected_hang`, and the lost rank is still named in `lost_ranks`. `rank_silent` lists the ranks that are not stopped briefly, as Python does: rank, state, last_step and attempt.

## Consequences

A change to how either reader labels a stall must be made in both, with the shared cases, or the two readers disagree on the same status.

## Where

- server/src/watchdog/tests.rs
