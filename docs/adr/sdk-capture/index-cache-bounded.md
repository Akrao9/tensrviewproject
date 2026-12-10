# Index tensors for sets of parameters read together are kept in a least-recently-used cache of 32

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`Session._index` keeps index tensors on the session's device for each set of parameters read together. Routed experts that get no gradient when unused make a new set at almost every step.

## Decision

The cache holds at most `INDEX_CACHE_SIZE` (32) tensors and drops the one used least recently, rather than keeping one tensor per set seen.

## Consequences

Device memory for index tensors stays bounded on mixture-of-experts models; a set not seen recently is built again.

## Where

- sdk/src/tensorquill/capture.py
