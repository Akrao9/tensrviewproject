# A warning given while init runs points at the line that called init

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lane AR-7. `manifest.at_the_caller` keeps the frame that called `init` while it runs; `manifest._pointing` turns it into a stacklevel.

## Decision

`_warn` passes `stacklevel=_manifest._pointing(stacklevel + 1)` rather than its own stacklevel, so a warning given while `init` runs names the caller's line.

## Consequences

Outside `init`, the warning keeps its own stacklevel.

## Where

- sdk/src/tensorquill/capture.py
