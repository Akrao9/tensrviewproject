# A malformed record in the all-ranks CLI path is raised to main, never turned into a usage error

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`MalformedRecordError` is a subclass of `ValueError`, and the all-ranks CLI path turns a ValueError into a usage error. The all-ranks view reads no step record today.

## Decision

The `except MalformedRecordError: raise` comes before `except ValueError`, so `main` says it.

## Consequences

Reordering or merging the two handlers would report a malformed record as a usage error.

## Where

- sdk/src/tensorquill/evidence.py
