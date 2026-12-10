# For an incident flagged since its first sample, the row keeps its start step and its reportable step apart

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A router flagged since its first sample (DETECTOR_RULES_CONTRACT.md, part 3; lane AD5): `step` is when it began, and it became reportable later.

## Decision

`_first` copies `since_start` and `reportable_step` beside `step` for such an incident rather than giving one step.

## Consequences

The printed listing says "<kind> since step S, reportable at step R".

## Where

- sdk/src/tensorquill/runs_rows.py
