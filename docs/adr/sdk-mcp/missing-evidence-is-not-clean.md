# An answer says nothing it did not read: missing evidence is not a clean run

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

list_runs reports each run's run_state from its evidence file, which may not have been written.

## Decision

A row says nothing it did not read: `run_state` null with `evidence.state` "missing" means no evidence file was written for that run, not that the run is clean.

## Consequences

An agent must not read a null run_state as healthy.

## Where

- sdk/src/tensorquill/mcp_other_runs.py
