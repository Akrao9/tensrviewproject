# A hang is confirmed only by a second source: a complete flight-recorder dump newer than the last recorded step

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The stream alone can only suggest a hang (`suspected_hang`).

## Decision

A stuck collective in PyTorch's own dump upgrades a `job_stalled` or `rank_silent` incident assessed `suspected_hang` to `confirmed_hang` (`corroborated_by: collective_hang`) only when the dump is complete and was written after the last step TensorQuill recorded; an old or partial dump proves nothing about now. Only stall incidents are corroborated: the status also lists `duplicate_batches`, which has no assessment.

## Consequences

Bug prevented: lane U7 (Nov 19, 2026) found the upgrade raised KeyError on a `duplicate_batches` incident.

## Where

- sdk/src/tensorquill/evidence_liveness.py
