# Scalars added to the newest held step are summed outside the lock and the row is replaced, not changed in place

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A `log` under "eval" on another thread may replace the newest step's scalar row at any time; a held step's scalars must be read again when it is written.

## Decision

In `_add_to_newest` the sum is a device operation made outside the scalars lock; under the lock the row is replaced only if the value added to is still there, else the sum is made again, at most 100 times, and the last is stored whatever came between. A held step's row is replaced (`{**row, **values}`), not changed in place, and marked (`_mark_held`), so its scalars are read again, in one transfer, only when it is written; no tensor is read at log time.

## Consequences

No device work under the lock and no lost update from a concurrent eval log.

## Where

- sdk/src/tensorquill/capture.py
