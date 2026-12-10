# DTensor is imported in a guard

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

DTensor (tensor parallelism) is absent from builds of PyTorch without torch.distributed.

## Decision

`from torch.distributed.tensor import DTensor` is tried at import and `_DTensor` is None when it fails; every use checks for None.

## Consequences

The package imports on such builds.

## Where

- sdk/src/tensorquill/capture_stats.py
