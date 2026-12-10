# A mirror wrapper copies the tracker's name, docstring and __wrapped__ but not its __dict__, and runs eagerly under torch.compile

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Other libraries keep markers in a function's `__dict__`; `inspect.signature` follows `__wrapped__`. The optimizer and scaler hooks in `capture.py` run eagerly where a compiled function calls them.

## Decision

`functools.update_wrapper(wrapper, original, updated=())`: the tracker's name, docstring and `__wrapped__` (so `inspect.signature` reads the tracker's), not its `__dict__`. The wrapper is passed through `torch.compiler.disable`, so it runs eagerly where a compiled function calls the tracker, as those hooks do: the tracker's call breaks the graph there anyway.

## Consequences

Copying `__dict__` could carry another library's markers onto our wrapper. The disable adds no graph break the tracker call did not already cause.

## Where

- sdk/src/tensorquill/mirror.py
