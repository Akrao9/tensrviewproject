# The optimizer hooks and the scaler.update wrapper run under torch.compiler.disable

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`optimizer.step()` can be called inside a function `torch.compile` traces (`init` there too, say). Traced, these hooks would make Dynamo warn on what it cannot trace, which `python -W error` raises into the step.

## Decision

The global optimizer step hooks and the `scaler.update` wrapper are wrapped in `torch.compiler.disable` and run eagerly.

## Consequences

Outside tracing the wrapper only adds a call.

## Where

- sdk/src/tensorquill/capture.py
