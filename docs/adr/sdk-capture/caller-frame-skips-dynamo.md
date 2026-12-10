# The caller frame search skips torch._dynamo's folder, where torch.compiler.disable's wrapper runs

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`torch.compiler.disable`'s wrapper runs in `torch/_dynamo/eval_frame.py`; its frames sit between a hook that runs eagerly under it and the code that called the hook.

## Decision

`_DYNAMO_DIR` is the folder of `torch._dynamo`, which `_caller_frame` passes over to find the code that called the hook.

## Consequences

A frame search without it would name PyTorch's wrapper instead of the job's code.

## Where

- sdk/src/tensorquill/capture.py
