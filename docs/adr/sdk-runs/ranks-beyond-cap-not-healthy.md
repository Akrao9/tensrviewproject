# Ranks above MAX_EXPECTED_RANKS keep a local run from reading healthy

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Ranks above the cap are counted, never listed (XC6), and are in no value of the combined evidence.

## Decision

When `beyond` is above 0 the row's run state is raised to at least `unknown` (by `RUN_STATES` order).

## Consequences

A run is never shown healthy while ranks it counts were not judged.

## Where

- sdk/src/tensorquill/runs_rows.py
