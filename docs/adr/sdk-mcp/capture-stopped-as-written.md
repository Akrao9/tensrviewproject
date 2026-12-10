# A rank's capture_stopped is shown as the server's status wrote it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

DETECTOR_RULES_CONTRACT.md part 7: a stopped rank's status carries `capture_stopped` with the last committed step, null when none was committed; step 0 is a step.

## Decision

get_all_ranks_status shows a rank's `capture_stopped` as written (copied by _capture_stopped, with only the reason capped), so `step` 0, `step` null and no `step` stay three different things.

## Consequences

A reader that normalised the entry would merge "stopped at step 0", "stopped before any step" and "step not known".

## Where

- sdk/src/tensorquill/mcp_status.py
