# The server's reason lines are shown under the verdict only when they add something and are not older than a report read

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The run view's lead is built from the ranks' reports and the run's status together (runStanding, verdictLines). The server's run-state reasons "no_steps" and "ranks_unknown" can lag a report the page has just read.

## Decision

A line of the server's own is shown under the lead only when it adds something the lead does not say and does not contradict what the page has just read (serverLines). "no_steps" and "ranks_unknown" are either said by the lead (no judge, a rank with no report) or older than a report the page has read; then the page says "The server has not yet taken the report into its state." (NOT_YET_TAKEN) instead of the server's line. A reason is older when the page read, for "no_steps", any rank's current and up-to-date report, or for "ranks_unknown", such a report for every rank it names; a report of an older attempt, or behind the store, makes the line true. No sentence is printed twice.

## Consequences

Printing every server reason would contradict the lead the page has just read.

## Where

- server/ui/js/logic/verdict.js
