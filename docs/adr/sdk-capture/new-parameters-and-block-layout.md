# A block is decoded with the parameter list and column width it was made with; a parameter added mid-run starts with "not known"

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`_take_unfrozen` can add parameters frozen at `init` once they become trainable, after earlier blocks were queued. The gradient rows have two columns a parameter, or four with the weight check (`Session.__init__`). Blocks are tuples queued for the writer.

## Decision

A new parameter's previous weight norm and weights-before are filled with NaN: with no earlier norm to compare with, its first check is "not known". `_decode` uses the parameter names the block was made with (`param_names`), not the session's current list, because `_take_unfrozen` may add some after the block was queued; it reads the gradient row width from the block's own size, so a block is decoded as it was made. `_BLOCK_FIELDS` lists the parts of a queued block in `Session._decode`'s parameter order, which `_put` relies on when it pads a block.

## Consequences

A block already queued keeps the names and layout it was made with across a change of parameters.

## Where

- sdk/src/tensorquill/capture.py
