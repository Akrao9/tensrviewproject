# The cross-GPU drift check compares every trainable parameter by default, or only the replicated ones under tensor parallelism

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Under data parallelism every trainable parameter is the same on every rank; under tensor parallelism each rank holds a different shard of most weights.

## Decision

`_select_replica_params(params, replica_params)` chooses what the drift check compares: every trainable parameter when `replica_params` is None, else those a filter or list selects.

## Consequences

sdk/README.md:1316 tells the user to pass `replica_params=` under tensor parallelism.

## Where

- sdk/src/tensorquill/capture_options.py
