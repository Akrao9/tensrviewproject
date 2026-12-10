# At a load the model's tensors are read from each module's own tables, never through state_dict(), and no tensor value is read

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A checkpoint's tensors are compared with the model's at a load only (CHECKPOINT_TENSOR_CONTRACT.md, kept in planning/contracts). A distributed wrapper's `state_dict()` export can gather from other ranks, and a state-dict hook may do anything.

## Decision

The model is read through `torch.nn.Module`'s own functions on each module's parameter and buffer tables, never `state_dict()`. Only names, shapes, `requires_grad` and which names are one parameter are read; no tensor's values, so nothing waits on a device. The checkpoint's side is the names and shapes of the mapping already in memory.

## Consequences

The check adds no collective and no device sync at a load, and runs no user hook.

## Where

- sdk/src/tensorquill/data.py
