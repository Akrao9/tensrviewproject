# A trend over a step past a float's range is none, not an error

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A step is any integer of 0 or more; one past a float's range has no place on a line.

## Decision

`robust_trend` returns None on the OverflowError of turning such a step into a float; `_TrendSeries.trend` sets both step medians to 0.0, so no slope is found.

## Consequences

An absurd step number costs the trend, not the evidence.

## Where

- sdk/src/tensorquill/evidence_trends.py
