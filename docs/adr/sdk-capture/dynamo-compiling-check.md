# session.log tells tracing apart with torch.compiler.is_dynamo_compiling, not is_compiling

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`log` reads at every call whether it is being traced. On PyTorch 2.15, `torch.compiler.is_compiling` holds its flag True on every thread for a whole compilation (torch/_dynamo/convert_frame.py), so a `session.log` on another thread took the traced branch.

## Decision

`_is_dynamo_compiling` is `torch.compiler.is_dynamo_compiling`, bound once. It returns False when run and is read as True only by Dynamo's tracing, on PyTorch 2.6 and 2.15 alike (torch/compiler/__init__.py).

## Consequences

A `session.log` on another thread during a compilation takes the eager path.

## Where

- sdk/src/tensorquill/capture.py
