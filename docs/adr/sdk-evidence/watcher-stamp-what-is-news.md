# What the watcher counts as news, and so rewrites the evidence file for

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The watcher rewrites the evidence file only when its stamp changes. Several changes come with no new record.

## Decision

The status stamp includes each rank's attempt and `attempt_without_steps` (a job started again is news, L6) and each stopped rank's stack signature (where it is, not for how long: a stack that arrives or moves is news). The server-report stamp includes the look's state, so a file written inside the wait says the report is not current and is rewritten once the same report is current again. The records stamp includes the end marker's state (it appears after the last record, so its arrival alone is news) and the thresholds taken from the rank's report (wave AF-W, the author's follow-up: a server that now applies others is news with no new record, and the parts are judged again under them). In the all-ranks view the server's replica result changing is news (contract 7: a verdict is due at the next look), and so is a change in the rows the server dropped (L22), which the view's `watchdog` block carries; absent, each leaves the stamp as before. The all-ranks view compares with what was written, not with the last look: a rank inside its wait is written and compared as its last current look, so one that comes back with the report it had is no news.

Since Dec 11, 2026 a server's report is stamped by its `revision`, the SHA-256 of the text `read_server_report` read (set only once the text parsed, so a torn read is not a new report), beside its attempt, last step, steps and rebuilds, by both watchers: a report whose thresholds or incidents changed with none of those (a `starve_window` from 50 to 1,000, an incident added at the same last step) is news. The revision is made from the bytes the reader already holds, so the store's layout and the report's keys are unchanged. The status stamp includes each rank's rows not stored (`dropped_rows`, `refused_batches`, `rows_not_newer` and their key counts) and each capture stop by its reason and step as `capture_stopped_in` reads it, not the entry itself, whose `seconds` grows at every write of the status; it also holds `world_size`, `silent_floor_seconds` and `critical_seconds`, which the evidence's `watchdog` block shows. The same rows-not-stored and stop stamp is part of the key that ends the wait for a lagging report, so those are written at once inside the wait, while steps stored and a heartbeat are not. The records stamp includes the lines left out, so a complete line that is not JSON, appended alone, is counted in the file at that look as a single look counts it.

## Consequences

History: before Dec 11, 2026 a report changed at the same attempt, last step, steps and rebuilds, a rank's rows not stored seen by one rank's watcher, and a line left out appended alone were not written until something else changed. Before the thresholds were stamped, nothing was written until the next record, and the file showed the run under thresholds no longer in force.

## Where

- sdk/src/tensorquill/evidence_watch.py
