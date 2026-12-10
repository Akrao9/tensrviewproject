# An evidence file whose run_state is not an object is unreadable to the listing

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Every reader of the row takes the run state as an object (its state, its reasons).

## Decision

`_read_evidence_file` returns the file as `unreadable`, with the type named, when `run_state` is neither an object nor null.

## Consequences

A malformed run_state cannot reach the row's readers.

## Where

- sdk/src/tensorquill/runs_rows.py
