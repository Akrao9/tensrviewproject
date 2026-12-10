# A listing waits on doubtful statuses for all its runs together, within one budget

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A status whose time disagrees with this reader's clock is watched a moment before it is judged (`evidence.read_status_once`).

## Decision

`list_runs` builds every row inside `status_wait_budget(STATUS_RECHECK_BUDGET_SECONDS)`, so the watching is bounded for all the runs together, not per run.

## Consequences

A listing of many runs does not wait once per run; a run met once the budget is spent is not watched, and says so.

## Where

- sdk/src/tensorquill/runs_listing.py
