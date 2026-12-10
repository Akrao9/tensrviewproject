# The Trainer batch watch pairs batches with indices across resume skips and subclasses, with bounded pending state

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

On a mid-epoch resume `Trainer._run_epoch` wraps the tapped sampler in `SkipBatchSampler` (or `DataLoaderShard` skips inside `__iter__`), so the underlying sampler yields the skipped index lists before the first live batch. A `training_step` may be skipped or raise after `get_batch_samples` noted a batch. A Trainer subclass may copy the batch dict before `training_step`.

## Decision

The skipped index lists are dropped from the tap FIFO; if the tapped object is already a `SkipBatchSampler` (`sampler_skip > 0`) its own `__iter__` skips before yielding, so only `batch_index` advances. Pending entries are kept to at most 512. When `id(inputs)` finds no pending entry, the oldest exact pending entry is popped in FIFO order.

## Consequences

Indices stay paired with their batches after a resume, and pending state cannot grow without bound.

## Where

- sdk/src/tensorquill/huggingface.py
