# init is wrapped so every warning it gives names the line that called it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`init` is also wrapped by `torch.compiler.disable`, which adds frames between the caller and `init`. Provenance: lane AR-7.

## Decision

`init` is decorated with `_manifest.at_the_caller`, so every warning `init` gives names the line that called it.

## Consequences

Removing the decorator makes init's warnings point inside TensorQuill or PyTorch.

## Where

- sdk/src/tensorquill/capture.py
