# A batch hash packs only exact Python ints on its fast path and hashes each batch length before its bytes

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A step's `batch_hash` is BLAKE2b over each batch's bytes (data.py module docstring). The common batch is a batch sampler's list of Python ints, packed as little-endian int64 with `array("q")` in one C loop. `array("q")` also accepts anything with `__index__`, a one-element bool tensor among them, which it would pack as 1.

## Decision

The fast path is taken only when every item's type is exactly `int` (`set(map(type, values)) == {int}`); any other batch is read item by item, and an integer one then packs the same bytes. Before each batch's bytes the hash takes the batch's length (8 bytes, little-endian), so the concatenations [1, 2] + [3] and [1] + [2, 3] give different hashes.

## Consequences

A bool tensor in a batch is never hashed as the integer 1 on the fast path. Two steps that drew the same indices split into batches differently do not share a hash.

## Where

- sdk/src/tensorquill/data.py
