# The run view is drawn again as the reader brings each page of ranks' reports and attempts

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The ranks' reports and attempts come a page of ranks at a time (run-data.js, listenReads).

## Decision

follow() adds one listener per view owner (ctx, kept in a WeakSet), released with it through onTeardown. After each page the view is drawn again from what was read (withReads), unless its signature is the same as the last drawing; it is compared there, not with unchanged(), which would also say the view was read just now. A view drawn as last known is drawn once and not redrawn from pages; the next good read draws it whole with what the reader holds then. The read line is set to data.readAt, so it says when the run was read, also when the view is drawn again from the reader's pages.

## Consequences

A redraw from a page never makes the read line claim a newer read than the one made.

## Where

- server/ui/js/views/run.js
