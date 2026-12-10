# compare adds replaced_records and provenance_differs only when they have something to say

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

EV-01 added `provenance_differs`; `replaced_records` came with resolving attempts. Results of runs that need neither must stay as they were.

## Decision

`replaced_records` is in a run's description only when rows were left out, and `provenance_differs` only where the two runs' provenance differs.

## Consequences

A result on resolved rows, or of runs that agree in their provenance or never state it, is unchanged by these keys.

## Where

- sdk/src/tensorquill/divergence.py
