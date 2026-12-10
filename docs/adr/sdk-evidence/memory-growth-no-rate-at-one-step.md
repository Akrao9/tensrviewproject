# memory_growth has no rate per step when its readings are at one repeated step

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A rate per step needs the readings to span steps. Readings at one repeated step (itself `repeated_steps`) divided by zero and took the whole report down (lane U7, Nov 19, 2026).

## Decision

The rule sets `bytes_per_step` (and `steps_to_total`) to None when the last step is not after the first; the sentence then says every reading was at that step, so there is no rate per step. A report gives a null rate there, so the sentence takes any rate that is not a number as none.

## Consequences

Growth at one repeated step is still reported, without a rate or a time to full.

## Where

- sdk/src/tensorquill/evidence_system.py
