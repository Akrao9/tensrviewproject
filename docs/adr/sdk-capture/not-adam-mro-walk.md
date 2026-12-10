# Adam and AdamW are found by walking the MRO from the optimizer's class towards PyTorch's

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Only `torch.optim.Adam` and `AdamW` and subclasses that leave the step alone are read for update size.

## Decision

The walk goes from the optimizer's own class towards PyTorch's: reaching Adam or AdamW before any class that defines its own step (`_init_group` or `_own_step`) means the step is PyTorch's. AdamW is named beside Adam because before PyTorch 2.7 it is a class of its own, with its own step.

## Consequences

A subclass that overrides the step is refused with a reason.

## Where

- sdk/src/tensorquill/capture.py
