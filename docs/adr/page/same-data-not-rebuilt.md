# A read again that finds the same data only says when it read; the view is not rebuilt

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Live views are read again every 5 s. Rebuilding the page on every read would lose what the reader holds.

## Decision

views/common.js keeps what each view last drew per route key (`drawn`, JSON of the data). unchanged() answers true when the same data were drawn and the view is not empty; then only the read lines get a new read time and are drawn again, and the page is not rebuilt, so focus, selection, folds and the chart stay as they are. The run view's signature leaves out the times the server wrote its reads, so a live run that has not moved is not drawn again.

## Consequences

After a failed read the memory is cleared (see failed-read-said-and-retried), so the next good read draws whole.

## Where

- server/ui/js/views/common.js
- server/ui/js/views/run.js
