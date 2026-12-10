# What the watcher counts as news, and so rewrites the evidence file for

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The watcher rewrites the evidence file only when its stamp changes. Several changes come with no new record.

## Decision

The status stamp includes each rank's attempt and `attempt_without_steps` (a job started again is news, L6) and each stopped rank's stack signature (where it is, not for how long: a stack that arrives or moves is news). The server-report stamp includes the look's state, so a file written inside the wait says the report is not current and is rewritten once the same report is current again. The records stamp includes the end marker's state (it appears after the last record, so its arrival alone is news) and the thresholds taken from the rank's report (wave AF-W, the author's follow-up: a server that now applies others is news with no new record, and the parts are judged again under them). In the all-ranks view the server's replica result changing is news (contract 7: a verdict is due at the next look), and so is a change in the rows the server dropped (L22), which the view's `watchdog` block carries; absent, each leaves the stamp as before. The all-ranks view compares with what was written, not with the last look: a rank inside its wait is written and compared as its last current look, so one that comes back with the report it had is no news.

## Consequences

History: before the thresholds were stamped, nothing was written until the next record, and the file showed the run under thresholds no longer in force.

## Where

- sdk/src/tensorquill/evidence_watch.py
