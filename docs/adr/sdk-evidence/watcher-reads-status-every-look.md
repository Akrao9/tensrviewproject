# The status is read at every poll, and a single look watches a status whose clock disagrees

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A hung job writes no new records. A watcher that looks once (`polls=1`, the command line without --watch) has no later poll to see the status change.

## Decision

The server's status file and any local external sources are read on every poll, even while waiting on --report-grace. A single look reads the status with `read_status_once`, which watches a status whose time disagrees with this reader's clock for a moment; a watcher with later polls uses `read_watchdog`. The one-shot CLI path reads the status beside the input with `read_status_once` too.

## Consequences

A watcher sees a status change while no record arrives.

## Where

- sdk/src/tensorquill/evidence.py
- sdk/src/tensorquill/evidence_watch.py
