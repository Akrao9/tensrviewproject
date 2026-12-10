# One-shot iterables of sample indices are turned into a list once

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

An iterator of indices passed to `data()` would be exhausted by the first reader.

## Decision

Indices that are an iterable other than a list, tuple, str, bytes, bytearray, memoryview or tensor are materialized once, so `batch_reference` and `_data_step.add` read the same sample IDs.

## Consequences

Hashing does not see an exhausted iterator.

## Where

- sdk/src/tensorquill/capture.py
