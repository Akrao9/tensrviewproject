# The mirror reads only exact torch.Tensor or Parameter scalars, never a tensor subclass

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Tensor subclasses include DTensor, fake tensors and functional tensors.

## Decision

`_number` checks the exact type (`type(value) is torch.Tensor` or `torch.nn.Parameter`); any subclass is `_MISSING`, before the CPU, layout, 0-dim and dtype checks.

## Consequences

A DTensor or fake tensor logged to a tracker is not mirrored.

## Where

- sdk/src/tensorquill/mirror.py
