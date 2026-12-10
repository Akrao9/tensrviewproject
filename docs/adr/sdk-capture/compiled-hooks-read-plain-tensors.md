# Under torch.compile hooks read only plain tensors and Parameters

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The author's decision on lane T2's item 3, option (b). Under tracing an op a subclass refuses fails the trace before any `except` could see it, and a subclass's type does not tell one that would fail from one that would be read.

## Decision

`_PLAIN_TYPES = (torch.Tensor, nn.Parameter)`: under compile any other subclass is refused by its type alone (`_compiled_subclass`), well-behaved ones included. In eager mode the hooks' `try` still catches what raises, so nothing is refused for its type.

## Consequences

Also stated in `_unusable`'s docstring (capture_routers.py).

## Where

- sdk/src/tensorquill/capture_stats.py
