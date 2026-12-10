# A bool routing map is counted as it routes, leaving out entries whose paired float is exactly zero

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Megatron's `TopKRouter` returns `(probs, routing_map)`. `pad_to_capacity` adds padding to the map.

## Decision

Each expert's count is the tokens the map routes to it, so an assignment dropped at capacity is not counted, and a token with fewer than top_k assignments adds only what it has. Entries whose paired float is exactly zero are left out: the padding `pad_to_capacity` adds, and with it a real assignment whose weight is exactly zero (an underflow, say).

## Consequences

Stated also in `_routing_map`'s docstring and sdk/README.md:42.

## Where

- sdk/src/tensorquill/capture_routers.py
