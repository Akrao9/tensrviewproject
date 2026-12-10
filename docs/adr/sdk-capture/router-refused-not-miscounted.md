# A router output that cannot be the routing is refused, never counted wrongly or written as zeros

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

An integer tensor in the output is taken as the chosen expert indices, top_k a token. A router that returns per-expert token counts first (nanoMoE's) would be counted as indices and give wrong loads with no error. Counting nothing writes zeros that read as a router that routed no token.

## Decision

The integer tensor's size is checked against the tokens from the router's first argument (shapes alone, independent of the data); the session warns once and the router is not counted. An output with no integer or floating-point tensor at its top level (only the top level is looked in, `_first_tensor`), and logits whose width is not n_experts, are refused rather than counted as nothing.

## Consequences

sdk/README.md:41 lists these refusals.

## Where

- sdk/src/tensorquill/capture_routers.py
