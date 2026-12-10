# With step(closure), gradients are read after the step

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

With `step(closure)` the closure runs forward and backward inside the step; Lightning steps this way.

## Decision

When a closure is passed, the lead's gradient read is made in the after-step hook instead of before, and a non-lead optimizer reads its own gradients after its step.

## Consequences

Gradients read are the ones the closure's backward made, not the previous iteration's.

## Where

- sdk/src/tensorquill/capture.py
