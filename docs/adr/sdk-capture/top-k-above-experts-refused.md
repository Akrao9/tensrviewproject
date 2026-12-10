# A router whose top_k is above its number of experts is refused on every path

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The share detectors judge an expert's share against 1/top_k (`moe_top_k`). No router chooses more distinct experts for a token than it has. Before (C06), such a top_k was only written down, and its ids were judged against the wrong limit.

## Decision

The hook refuses a router with `top_k > n_experts` on the default integer path and on the `indices=` path even when its ids number top_k per token (L19), and on the routing-map path (a map routes a token to each expert at most once, so it cannot hold top_k assignments a token; L19, C06's refusal). Decided from the `Router` alone, after the count checks that name their own reason, so it is the same under `torch.compile`. In `_refusal`, a `top_k=` fix whose ids per token exceed the experts is dropped (no top_k would count them) and the usual two fixes are named.

## Consequences

Stated in the Router docstring (capture_routers.py:70-72) and sdk/README.md:42.

## Where

- sdk/src/tensorquill/capture_routers.py
