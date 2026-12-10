# Each optimizer's gradients are read at its own step

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Since Dec 5, 2026 (`_read_own_grads`).

## Decision

The positions read into the pending step, by any optimizer's step or the step's end, are kept, with whether such a read was made by an optimizer that is not the one ending the step, so the step has gradients even if its end reads none. Kept too: where each optimizer's parameters sit in `_params` with the sizes that was judged at, the lead's newest read set, and a scratch for a read merged into a step already ended.

## Consequences

A step whose end reads no gradient still carries the gradients its other optimizers read.

## Where

- sdk/src/tensorquill/capture.py
