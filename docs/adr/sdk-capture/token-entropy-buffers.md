# Token entropy has its own float buffers beside the int64 router counts, made only with token_entropy=True, and the writer owns the refused map after init

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Router counts are int64 and cannot hold a float.

## Decision

With `token_entropy=True` each router read from its logits gets `[sum of H, tokens, tokens whose row read as probabilities]` (`_token_entropy`) and a ring of them, marked, zeroed, copied and kept wherever the counts are; float64, or float32 on MPS. None of it is made without the option, so the hooks and the flush are as they were. `_entropy_refused` holds each router whose entropy is not read, with why: those refused before any hook, then those the writer finds (`_decode`), which owns the map after `init`; those written under `token_entropy_refused` are named once each, on the first record of a block.

## Consequences

The option costs nothing when off.

## Where

- sdk/src/tensorquill/capture.py
