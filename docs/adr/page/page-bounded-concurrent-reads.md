# The page reads a page of 16 ranks two at a time, leaving the server's read permits for others

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The read API runs four reads at once (max_reads 4) and answers 503 busy to a read that waits 2 s for a permit (busy_after; server/src/http.rs:267-269). The run view reads every rank's report and attempts.

## Decision

limited(tasks, width) in server/ui/js/api.js runs at most `width` reads at once, so a long list does not hold every read permit of the server. run-data.js reads ranks a page of 16 (PAGE_RANKS) at a time, two at once (WIDTH 2), so the page leaves room for the view's own reads and for other clients.

## Consequences

Raising WIDTH towards 4 would make the view's own reads, and other clients, wait and turn 503 busy.

## Where

- server/ui/js/api.js
- server/ui/js/run-data.js
