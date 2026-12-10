# The age of a last-known view is brought up to now each second in place, never by rebuilding; aria-live text carries no age

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A view drawn as last known says its age ("read 15 s ago"); the age must move while reads keep failing.

## Decision

Each second shell.tick redraws the read line and, while reads fail, rewrites the age inside the last-known view's own elements (retimeLastKnownIn, logic.retimeLastKnown); the view is not rebuilt, so focus, hover, the elements and its live region stay as they are. After a view is drawn as last known, markLastKnown gives data-last-known to the elements whose own text nodes are a last-known text. Text inside an aria-live region is left out: a live region is announced once, when the view enters the last-known state. The run ribbon's caption is such a region: while last known it says so without an age, and the age that counts on each second is in an element beside it (.ribbon-age), outside the region (logic.captionLastKnown).

## Consequences

Held by views.test.mjs "the tick brings the age up to now in place: the focused element stays, the live region is not rewritten".

## Where

- server/ui/js/shell.js
- server/ui/js/views/common.js
- server/ui/js/views/run.js
