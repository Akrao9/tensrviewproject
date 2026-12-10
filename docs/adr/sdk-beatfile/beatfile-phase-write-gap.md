# Beat-file writes made for phase changes are at least 0.25 s apart

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A training loop may set the phase many times a step. Measured on Nov 28, 2026 on an arm64 Mac, CPU, a 4x4 linear model with the phase set twice a step (the comment points to the lane's report for the figures).

## Decision

`MIN_WRITE_GAP_SECONDS` = 0.25: at most four writes a second for phase changes, whatever the training loop does, with the state of the moment written last. A stop and the first write are not held back.

## Consequences

The beat file can trail the true phase by up to 0.25 s.

## Where

- sdk/src/tensorquill/beatfile.py
