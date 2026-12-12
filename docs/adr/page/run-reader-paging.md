# One reader a run reads the ranks' reports and attempts in paged passes, reports first, keeping old same-attempt reports until re-read

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The run view reads every rank's report and attempts, while the summary can say a report changed on every read. A view can be drawn again from what the reader holds, after the page's own reads.

## Decision

run-data.js keeps one RunReader a run. It holds each rank's report and attempts as last read, reads those the run's summary says changed, one pass at a time and a page of ranks at a time (no read of a rank overlaps another of it, and a view's reads again never start a second pass), and tells its listeners after each page; with no listener it stops after the page it is reading, and a view's read counts as a listener while it waits. Each page reads reports first (the verdict waits on them), with ATTEMPTS_KEPT (4) ranks of the page kept for attempts while any report waits, so that on a run whose reports change at every read the attempts are still read. A failed read (`tries` counts reads of the same report or attempt) is due again RETRY_MS (10 s) after it, RETRIES (3) times, and is said until then. A rank read before whose report has changed since, of the same attempt, shows the report read before, named with that report's own last step (logic earlierWords), and counts as being read, never as read, until a read answers with the report the summary names; one of another attempt is not shown. A report read is taken as current only when its attempt, last_step, steps and rebuilds equal those the run's summary gave for it (logic reportMatches; a fact the summary does not give is not compared); one that differs, older or newer, is kept out, said as being read and read again on the failed reads' timing, and said as not read once those tries are spent. A reader is let go (readersKept counts them) once it has no listener, no view's read waiting on it and no pass under way, so a run no longer shown keeps no reports or attempts; loadRun takes its reads from the reader it holds before letting it go, and data drawn again with no reader count every report as being read. loadRun records readAt so a view drawn again from the reader's pages says the time of those reads, not the page's.

## Replaced (Dec 11, 2026)

Until Dec 11, 2026 a report read before, of the same attempt, stood in the read count: a rank whose summary had moved from step 100 to step 200 counted as read while only the report through step 100 was held, and clearStanding then said "Checked and clear" whole. The incidents come from a separate read and were current; the stale part was that report's kind_checks and not_checked, so a kind that had turned insufficient still counted as clear, which broke the page's first rule. The report read before stays shown, because hiding it would empty the checked part on every live read, but it is named with its own step and keeps the run from being judged whole. The readers of runs no longer shown were kept for the life of the page (50 runs visited kept 50 readers and 150 report bodies in a Node check on Dec 11, 2026; 0 since).

## Consequences

server/README.md states the 16 ranks a page, two reads at once, 10 s and three tries, and that a report read before is shown with its step until its read answers. Going back to a run read before reads its reports again. Held by attempts.test.mjs ("a changed report of the same attempt is shown from the read before ...", "a mismatched answer read again three times ...", "the readers of runs no longer shown are let go ...") and logic.test.mjs ("a rank shown from its report read before ...").

## Where

- server/ui/js/run-data.js
- server/ui/js/logic/reports.js
- server/ui/js/logic/checked.js
