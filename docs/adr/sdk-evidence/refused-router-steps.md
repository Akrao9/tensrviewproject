# A refused-routers entry carries each router's own step

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Since Dec 4, 2026.

## Decision

The entry's `step` is the first of the routers' steps, and `steps` gives each router's own step, which a reader of one router takes.

## Consequences

A reader of one router does not take another router's step.

## Where

- sdk/src/tensorquill/evidence_moe.py
