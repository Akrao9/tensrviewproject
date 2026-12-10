# One rank's several files are read in contract 1's attempt order, with holders kept and only the steps resolve_attempts can cut

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A rank whose records are in several files (`more_files`) is read as `compare` reads it (lane X5, CLI-13), without holding the records.

## Decision

The attempts are ordered by contract 1 across the files: each file's own order first, then `ts`, then number; never path order (lanes W3, X5; `attempt_order_report`). A file holds an attempt whether or not its lines were already read from an earlier file: the holder is recorded before the skip of an identical line, so a copy sorting first leaves the file the attempt wrote, and its end marker, a holder. The furthest step `resolve_attempts` keeps is found from a few of each attempt's steps: its first and last, and its last below each other attempt's first, where every cut it can make falls.

## Consequences

The last step equals what a whole read gives, from a few steps per attempt.

## Where

- sdk/src/tensorquill/runs_ranks.py
- sdk/src/tensorquill/runs_rows.py
