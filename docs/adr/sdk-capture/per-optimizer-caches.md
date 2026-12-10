# Per-optimizer caches are keyed weakly and by group sizes, with an index cache sized to the optimizers seen

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Optimizers may not be hashable or weakly referenceable. In review of 175e54e2, an index made at each observed step was a blocking copy on CUDA (round 2), and a fixed-size index cache missed every time when cycling through one optimizer per parameter.

## Decision

Which compared parameters an optimizer holds, with their index on the observation's device, is kept per optimizer for its group sizes. The held-index cache holds at least twice the optimizers seen stepping (`max(INDEX_CACHE_SIZE, 2 * len(_held_at))`, 32 with few), evicting the least recently used. An optimizer that cannot be weakly referenced or hashed is not cached; its holdings and Adam-readability are judged at each step.

## Consequences

No blocking copy per step on CUDA and no cache thrash with one optimizer per parameter.

## Where

- sdk/src/tensorquill/capture.py
