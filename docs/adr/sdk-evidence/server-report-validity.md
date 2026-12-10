# When a server's incidents.json is unreadable, unusable or of other thresholds

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Until Nov 30, 2026 a report that was not UTF-8 raised out of every reader. A server from before Nov 16, 2026 judged gradients by their total alone and named stalled weights at the first onset only. A status from an older server may lack the `incidents` list. Contract 1: an attempt number is an identity, not an order.

## Decision

Not UTF-8 (a file cut or overwritten) is `unreadable` this time, as a cut file is. A report whose `spike_sustain` is not this version's is `unusable` (an older server wrote it). Only the thresholds the reader gave are compared; the rest are taken as the server applied them, and a report that does not list `below_precision` was made with "incident" (`BELOW_PRECISION_UNLISTED`, `_read_thresholds`). Attempts are compared by their place in the rank's stored order, not by number. Without the status's `incidents` list, the stream incidents are worked out here (`detect_watchdog_incidents`).

## Consequences

A bad or old report is said, never raised or read as current.

## Where

- sdk/src/tensorquill/evidence_status.py
