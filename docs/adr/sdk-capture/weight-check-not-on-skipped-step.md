# A weight check is never made on a step the loss scaler skipped; it is owed to the next step, which reads gradient norms for it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A step `scaler.update()` ended with no optimizer of this model stepping (and none stepping copies) is one the scaler skipped: its weights are the previous step's. This is told on the host with no sync. The record's own `step_skipped` is a separate thing: the scaler's verdict read at the flush, or the caller's, given to `step()`.

## Decision

`skipped = _commit_on_update and not _stepped and not _foreign_stepped`. A weight check due on a skipped step is not made; `_weight_check_owed` is set and the check is made on the next step. A weight check owed this way also turns on gradient reads for that next step (`_grads_wanted`), since the check needs that step's gradient norms.

## Consequences

An unchanged weight always means an optimizer step that left it alone, never a step the scaler skipped.

## Where

- sdk/src/tensorquill/capture.py
