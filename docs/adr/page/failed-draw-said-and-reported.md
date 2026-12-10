# A view that cannot draw what it read is said above the view and drawn as last known, and each failure is reported once on the console

Status: accepted. Recorded Dec 10, 2026.

## Context

The run reader (run-data.js, RunReader.run) calls each view that follows a run's reads after every page of ranks it reads. Until Dec 10, 2026 a listener that threw was caught with an empty catch: nothing was logged, and the view went on showing its old drawing with its live dot, check marks and "up to date", as if it were current, while the reader held newer reports.
## Decision

A listener that throws stops nothing: the reads go on and every other listener is still called after each page. The failure is reported with console.error, with the error, once per distinct failure: the key is where it happened, the error's name and its message (logic failureReport), so a poll that meets the same failure each time does not flood the console. Each reader and each shell keeps its own set of the keys it has reported (dom.reporter), at most 64, the oldest forgotten first, so a message that carries a step number cannot grow it without bound.

The view's owner is told (listenReads takes a second function; the run view passes ctx.failedDraw). The shell then treats the view as one whose latest reads are not shown: it forgets the drawn-data memory, draws the view again as last known through its own `stale` (with `drawFailed`, so the read line says "The latest reads could not be drawn" and not that the server is not answering), says above the view what failed (logic drawTroubleText), and reads and draws it again 5 s later, doubling to 30 s (logic retryDelay), whether or not the run is live. The first good read clears the trouble line and draws the view whole. The run view records what it drew only once a drawing has ended without an error, so its last-known drawing is of the last data it drew whole, not of the data that just failed. When the last-known drawing throws too, that failure is reported as well and the view is emptied: an old drawing is never left looking current, and the trouble line says nothing of it is shown.

## Consequences

The run view is the only view that follows the reader's pages. A later page of reads does not draw a view that is shown as last known; the next good read does. Held by attempts.test.mjs: "a listener that throws stops neither the reads nor the other listeners, and its failure is reported once", "a run view that fails to draw a page of reads is said above the view and shown as last known, and the next good read draws it whole", "a run view whose last-known drawing fails too is emptied, not left looking current"; and logic.test.mjs for the words.

## Where

- server/ui/js/run-data.js
- server/ui/js/shell.js
- server/ui/js/dom.js
- server/ui/js/logic/freshness.js
- server/ui/js/views/run.js
