# The all-ranks summary says whether the ranks' step records or the whole run are without incidents

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A stall or a silent rank belongs to the run, not to a rank's steps (`run_incidents`).

## Decision

With every rank current and no incident group, the line says "No incidents in the ranks' step records" when the run has run incidents, and "No incidents detected" otherwise.

## Consequences

The summary does not say "no incidents" over a run that has a run-level incident.

## Where

- sdk/src/tensorquill/evidence_summary.py
