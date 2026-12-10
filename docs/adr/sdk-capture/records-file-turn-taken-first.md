# A new session takes the records file's turn before anything else writes beside it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A session of an earlier attempt in the same process can still write late beside the records file.

## Decision

`_install` calls `take_turn(path, self.attempt)` first (`sink.take_turn`), so a late write of an earlier session there lands nowhere.

## Consequences

Only the newest session of a records file writes beside it.

## Where

- sdk/src/tensorquill/capture.py
