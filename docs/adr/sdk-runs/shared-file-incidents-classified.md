# Incidents from a shared file's evidence are classed by the run-state classifier

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lane V4, E4: any incident from a shared file's evidence made the run `unhealthy`, an observation among them.

## Decision

The incidents not already counted are given to `run_state` like every other incident, and the worse of its state and the row's stands.

## Consequences

An observation is never a failure, here as elsewhere.

## Where

- sdk/src/tensorquill/runs_rows.py
