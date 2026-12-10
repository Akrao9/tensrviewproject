# The probe runs every 1,000 steps by default, the cadence of wandb.watch's histograms

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A probe pass runs a fixed batch through the model and costs a forward.

## Decision

`PROBE_EVERY` is 1000: probe passes are rare, like wandb.watch's histograms, which it logs every 1,000 batches by default.

## Consequences

The probe adds little cost per step; a probe-based signal is seen at most once every 1,000 steps unless `probe_every` is set lower.

## Where

- sdk/src/tensorquill/capture.py
