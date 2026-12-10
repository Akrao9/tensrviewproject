# Nothing read on the training thread at a flush or step needs a device sync

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A capture rule: nothing adds a GPU sync to the training thread (CLAUDE.md, rules of the capture path).

## Decision

At a flush, the system part read on the training thread is host-side allocator counters only: no GPU work, no sync (system.py). An optimizer snapshot keeps the optimizer's `step` as a detached clone of a tensor, on any device, read at the flush rather than now. A tensor learning rate on the GPU (capturable optimizers) would need a device sync to read, so `_learning_rates` leaves the learning rates out rather than stall the step.

## Consequences

Capturable optimizers record no `lr` from `_learning_rates`.

## Where

- sdk/src/tensorquill/capture.py
