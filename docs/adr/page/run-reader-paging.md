# One reader a run reads the ranks' reports and attempts in paged passes, reports first, keeping old same-attempt reports until re-read

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The run view reads every rank's report and attempts, while the summary can say a report changed on every read. A view can be drawn again from what the reader holds, after the page's own reads.

## Decision

run-data.js keeps one RunReader a run. It holds each rank's report and attempts as last read, reads those the run's summary says changed, one pass at a time and a page of ranks at a time (no read of a rank overlaps another of it, and a view's reads again never start a second pass), and tells its listeners after each page; with no listener it stops after the page it is reading, and a view's read counts as a listener while it waits. Each page reads reports first (the verdict waits on them), with ATTEMPTS_KEPT (4) ranks of the page kept for attempts while any report waits, so that on a run whose reports change at every read the attempts are still read. A failed read (`tries` counts reads of the same report or attempt) is due again RETRY_MS (10 s) after it, RETRIES (3) times, and is said until then. A rank read before whose report has changed since, of the same attempt, shows the report read before until its read answers; one of another attempt is not read yet. loadRun records readAt so a view drawn again from the reader's pages says the time of those reads, not the page's.

## Consequences

server/README.md states the 16 ranks a page, two reads at once, 10 s and three tries.

## Where

- server/ui/js/run-data.js
