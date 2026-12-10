# A failed read is said above the view, the view is drawn as last known, and the read is tried again with a backoff of 5 s doubling to 30 s until one succeeds

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Each view tells the shell after each read either ctx.read(live) or ctx.failedRead(error). The page must never read healthier than its data.

## Decision

After a good read, a live run is read again every POLL_MS (5 s) while the tab shows. After a failed read the shell says so above the view (the trouble line, logic troubleText), draws the view again as last known through its own `stale` (no live dot, no check, its lead with its age), draws the read line as not answering, and tries again 5 s after the first failure and twice as long after each next one, at most 30 s (logic retryDelay), until a read succeeds, whether or not the run was live. Order inside failedRead: the retry is scheduled and the drawn-data memory forgotten (forgetDrawn) first, then the trouble line is drawn in a try whose finally draws the view as last known, so nothing that fails while the view is drawn again can stop the retry or the trouble line. Because the memory is forgotten, the first good read after a failure draws every view whole again, whatever it reads, also when the data are unchanged. A view that throws before saying how its read went (an answer of an unexpected shape) is treated as a failed read in refresh(), so it is said and tried again; the error is rethrown, not swallowed.

## Consequences

A finished (not live) run whose read fails is still retried until a read succeeds. Held by views.test.mjs: "the shell draws the view as last known and the read line as failing when a read fails after a good one", "a view whose last-known drawing throws still gets its trouble line and its retry", "after the server comes back with unchanged data the view is drawn whole again and the trouble line cleared", "a view that fails outside its own reads is said as a failed read and read again, and its error is not swallowed".

## Where

- server/ui/js/shell.js
- server/ui/js/views/common.js
