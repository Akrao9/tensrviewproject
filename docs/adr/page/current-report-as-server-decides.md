# The page calls a rank's report current by the server's own rule

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The server's run state (run_state, now in server/src/watchdog/run_state.rs) decides which ranks have a current report. After a resume, a report of an older attempt judges nothing of the rank now. The page must not judge a rank the server does not.

## Decision

hasCurrentReport (logic/reports.js) calls a report current when it has a step, is of the attempt the status names for the rank (an entry with no attempt is attempt 0), and the rank's new attempt has stored something (no attempt_without_steps) and its capture has not stopped. Every view's ranks are joined with the status first (joinRanks; run-data.js, rowView): a joined rank with no entry (entry === null), or no status at all, has no current report, as the server says; a rank not joined (only in the module's tests) compares the summary's own attempt.

## Consequences

A change to the server's rule must be carried here. The comment that named "watchdog.rs, run_state" pointed at a function now in watchdog/run_state.rs.

## Where

- server/ui/js/logic/reports.js
- server/ui/js/run-data.js
