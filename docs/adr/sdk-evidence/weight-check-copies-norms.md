# A weight check keeps a copy of its norms

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`_weight_check` keeps the first and last checks' norms between feeds.

## Decision

`norms = dict(norms)`: the kept check holds its own numbers, not the caller's map.

## Consequences

The kept baseline is a copy taken at the check.

## Where

- sdk/src/tensorquill/evidence_trends.py
