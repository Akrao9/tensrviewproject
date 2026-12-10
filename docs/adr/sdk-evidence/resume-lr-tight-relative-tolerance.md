# RESUME_LR_TOLERANCE is a relative 1e-6

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`resume_lr_change` compares a resumed attempt's learning rate with the run's history at the resume step.

## Decision

`RESUME_LR_TOLERANCE = 1e-6`, applied relative to the expected (or first) value (`abs(n - e) > RESUME_LR_TOLERANCE * abs(e)`). It is that tight because the same scheduler restored gives the same value.

## Consequences

The judge reports the value as `resume_lr_tolerance` (judge.py).

## Where

- sdk/src/tensorquill/evidence_steps.py
