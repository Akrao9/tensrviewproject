# The status's stall incident is built as Python's _progress_incidents builds it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`incidents` is the same as Python's `detect_watchdog_incidents` (sdk/src/tensorquill/evidence_liveness.py). Contract 3 (capture stopped); STEP_AND_EVIDENCE_CONTRACT.md section 3 (the link to a stopped capture).

## Decision

A lost rank (its stream dropped and did not come back: a killed or crashed process, or the network) labels the stall `lost_connection` only when it explains it: every stopped rank is lost, or the whole job stalled, whose connected ranks then wait for the one that is gone. A degraded summary with no stopped and no missing rank comes from a rank whose capture stopped: no progress incident. A stopped rank whose capture had stopped gains `capture_last_step`, the last step the current attempt stored, or null when it stored none (`attempt_without_steps`: a step an earlier attempt stored is not this one's); the incident keeps its kind and carries the first such rank's (by rank) `capture_stopped`, unchanged, and `capture_last_step`, as Python's `_capture_stopped_keys`.

## Consequences

Python's `_capture_stopped_keys` docstring (evidence_liveness.py:336) and its comment at line 275 state the same; a change on one side must be made on the other.

## Where

- server/src/watchdog/run_state.rs
