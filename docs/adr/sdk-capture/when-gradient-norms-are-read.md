# Gradient norms are read on gradient-cadence steps, weight-check steps, and for the update size when the pre-clip total norm is missing

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Weight checks need the step's gradient norms. The update-size rule reads the rise of the total gradient norm before clipping. The record already has that total when clipping was seen this step (`clip_grad_norm`), unless a norm given this step could not be read, in which case the step has none (`record_grad_norm`).

## Decision

`_should_record_grads` turns gradient reads on when the gradient cadence (`grad_every`) is due, when a weight check is due, or when update sizes are recorded and either no clip was recorded this step or a given norm was unreadable (`_clip_unread`).

## Consequences

Removing the update-size or weight-check terms would leave those rules without the gradient norms they read.

## Where

- sdk/src/tensorquill/capture.py
