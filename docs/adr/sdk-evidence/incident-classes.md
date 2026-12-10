# Every incident kind has one class: invariant, anomaly or observation, the same table in Python and the server

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Each incident carries `class`, in `evidence.json` and in the server's `incidents.json` and `watchdog.json`.

## Decision

invariant: something that should never happen in a healthy run, by a fixed rule. anomaly: a statistical judgement against a baseline (the run's own history). observation: context that does not claim a failure, such as an intended change at a resume. Only invariants and anomalies make a run `unhealthy` (`run_state`). The server's table, `INCIDENT_CLASSES` in server/src/watchdog.rs, must be this one.

## Consequences

test_incident_classes.py holds the two identical.

## Where

- sdk/src/tensorquill/evidence_kinds.py
