# Optimizer-state tensors are numbered by id with a finalizer, not in a WeakKeyDictionary

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`optimizer_state_id` numbers each tensor of a checkpoint dict's optimizer state on first sight (lane H1). A `WeakKeyDictionary` compares its keys with `==`, which a tensor answers element by element.

## Decision

The map is keyed by `id(tensor)` while the tensor lives, and a `weakref.finalize` drops the entry when the tensor is freed, so an address used again is a new tensor with a new number.

## Consequences

Numbers are never given twice within an attempt and no tensor comparison runs.

## Where

- sdk/src/tensorquill/data.py
