# A job can stall before its first batch is stored, and the summary says so

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The capture holds `every` steps before it writes any, so a rank can be working and still have stored nothing.

## Decision

When no rank of a `job_stalled` incident has a `last_step`, the sentence says the job stalled before its first batch was stored, gives the heartbeats' work counter where one is above 0, and says a hang, a long startup (compilation, a data load) or a killed job look the same from there.

## Consequences

A stall with nothing stored is not worded as a stall at a step.

## Where

- sdk/src/tensorquill/evidence_summary.py
