# A layer's largest magnitude is kept with torch.maximum across microbatches, so a NaN stays

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Several forwards (gradient-accumulation microbatches) write one step's row.

## Decision

The largest magnitude is retained across forwards until the optimizer step with `torch.maximum`, which propagates NaN, so a later clean microbatch cannot hide it.

## Consequences

A NaN in any microbatch reaches the record.

## Where

- sdk/src/tensorquill/capture_stats.py
