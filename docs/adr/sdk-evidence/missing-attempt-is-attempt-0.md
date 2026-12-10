# A record without attempt is attempt 0

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A store's row of attempt 0 carries no `attempt`.

## Decision

`record.get("attempt", 0)`, as everywhere else in the evidence modules.

## Consequences

Rows from a store and from a file agree on attempt 0.

## Where

- sdk/src/tensorquill/evidence_trends.py
