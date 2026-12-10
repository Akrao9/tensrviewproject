# A view has one read at a time; a refresh asked during a read is queued once

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A refresh can be asked while a read runs, for example when the tab is shown again (visibilitychange in main.js). schedule() sets no timer while the tab is hidden.

## Decision

refresh() runs one read at a time for a view: a refresh asked while one runs sets pendingRefresh, and when the read ends the queued refresh runs once, if the tab shows and the run is live or reads are failing.

## Consequences

Bug prevented: an in-flight read that ended while the tab was hidden skipped scheduling, and a refresh dropped instead of queued left live polling stalled. Held by views.test.mjs "a visibility refresh asked while a read is in flight runs once that read ends".

## Where

- server/ui/js/shell.js
