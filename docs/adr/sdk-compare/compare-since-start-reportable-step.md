# An incident flagged since a router's first sample keeps its reportable step apart

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

DETECTOR_RULES_CONTRACT.md part 3 (now in planning/contracts), lane AD5: a router can be flagged since its first sample began at `step` and become reportable only later.

## Decision

When `since_start` is true, the entry carries `reportable_step` per run beside `first_step`.

## Consequences

Such an incident is never read as found at `step`.

## Where

- sdk/src/tensorquill/compare.py
