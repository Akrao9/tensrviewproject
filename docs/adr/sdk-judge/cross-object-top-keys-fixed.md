# Extra cross-rank results go under the object's `replica` key, since the intake fixes its three top-level keys

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The intake takes a cross-rank object with three fixed top-level keys (`duplicate_batches`, `ranks_compared`, `replica`) and takes `replica` as it is.

## Decision

The ranks whose batches or observations could not be read on some records are listed under `replica.columns_not_read` (readers then call the kind not checked, `evidence._cross_unread`). The ranks' activations compared (`activation_compare`) go under `replica.probe`, only for a run where a rank wrote a `replica_probe`.

## Consequences

The intake takes these results without a new top-level key.

## Where

- sdk/src/tensorquill/judge.py
