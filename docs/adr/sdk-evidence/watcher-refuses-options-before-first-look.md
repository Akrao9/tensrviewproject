# A watcher refuses bad options and thresholds before its first look

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

An error met at the first rebuild could come hours into a run.

## Decision

`watch` refuses an option `build_evidence` does not take as Python says it of a call (TypeError), then thresholds the detectors refuse and a bad interval, before the first look. `watch_all_ranks` checks its thresholds and interval the same way, since it may be called directly.

## Consequences

History: `server_binary`, which went with the Rust detectors, is among the options now refused.

## Where

- sdk/src/tensorquill/evidence_watch.py
