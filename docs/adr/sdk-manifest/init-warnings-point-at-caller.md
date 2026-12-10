# Warnings given during init point at the caller of tensorquill.init, through a kept frame, with a fixed stacklevel only as fallback

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`init` runs under `torch.compiler.disable`, whose wrapper adds frames that a fixed `stacklevel` cannot count on every PyTorch version (lane AR-7).

## Decision

`at_the_caller` keeps, per thread while `init` runs, the first frame above it outside PyTorch's folder, and `_pointing` turns that into the stacklevel. Where no frame is kept, `write_manifest` and `write_rank_settings` pass `stacklevel=4`: this function, `init`, the `torch.compiler.disable` wrapper around it, the caller.

## Consequences

History: a stacklevel of three once named the wrapper instead of the caller.

## Where

- sdk/src/tensorquill/manifest.py
