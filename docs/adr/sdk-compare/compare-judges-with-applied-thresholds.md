# Store parts judged by compare use the thresholds the server's last report applied

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

When a rank's report is not current, compare reads its parts and judges them with the Python detectors, as the watcher does.

## Decision

`applied_thresholds(look["report"])` is passed to `build_evidence` when a report says them; the default thresholds only when no report does. `judged` says which.

## Consequences

The incidents do not change with who judged them, server or reader.

## Where

- sdk/src/tensorquill/compare.py
