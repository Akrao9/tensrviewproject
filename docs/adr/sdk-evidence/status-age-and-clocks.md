# How a status's age is judged: a time range for written_at_ms, twice the refresh period, and a single look that watches instead of trusting the clock

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

While a run is unfinished the server rewrites `watchdog.json` at least every `refresh_seconds` (three looks; 30 s by default), changed or not. A status's age is this reader's clock less `written_at_ms`, so a reader ahead of the server's clock calls a live status old and one behind calls a dead server's status current. The file's modification time is stamped by whichever host wrote the file (the server's on its own disk, a file server's on a shared one, the copying host's for a store copied from S3 or GCS).

## Decision

`written_at_ms` is a time only from Jan 1, 2000 to a day after the reader's clock; any other value (not a number, a bool, NaN, an integer too large for a float, 0, negative, far ahead) is no time: no age is said and nothing raises. A status that claims a running server and is older than `STATUS_STALE_FACTOR` (2) times its refresh period is old, and nothing is watching the run for stalls. The watcher settles clock skew over its polls (`_StatusAgeTracker`); a reader that looks once (the CLI without --watch, `runs`, `compare`, the MCP server) watches a status that looks off by more than that either way, without the clock: a new `written_at_ms` means the server is writing it and the clocks disagree, none within the bound means old. Only a status that looks off is watched. The file's modification time is not used for the age: beside `written_at_ms` it compares two clocks on the writer's side and says nothing about now, and beside this reader's clock it disagrees as `written_at_ms` does; it is read only to tell when to read the file again. A single look watches at most `STATUS_RECHECK_SECONDS` (5 s); a refresh period needing longer (30 s needs 45.25 s) is not watched and the evidence says what is known.

## Consequences

A skewed clock does not by itself call a live server dead.

## Where

- sdk/src/tensorquill/evidence_status.py
