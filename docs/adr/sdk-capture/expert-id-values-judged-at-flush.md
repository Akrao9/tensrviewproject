# Expert id values are mapped into fixed slots on the device and judged at the flush; moe_unassigned and moe_left_out are explicit zeros when checked

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The author's decision on C06 and F1. Expert ids below 0 are no assignment (Megatron's -1); ids at or above n_experts match no expert.

## Decision

On the device, ids below 0 go to slot E (counted, not refused) and ids at or above n_experts to slot E+1, which refuses the router at the flush (`Session._judge_index_ranges`). Every slot is in range, so there is no device assert; device work only, no sync. `moe_unassigned` and `moe_left_out` are written with explicit zeros whenever the router was counted and the check applied, and left out when it did not apply. Readers take a missing value, every older record's included, as unknown.

## Consequences

A refusal for out-of-range ids comes at the flush, from the copy made anyway. Stated in the Router docstring and sdk/README.md:42.

## Where

- sdk/src/tensorquill/capture_routers.py
