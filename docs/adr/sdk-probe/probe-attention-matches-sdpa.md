# The probe's recomputed attention follows F.scaled_dot_product_attention's semantics

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Fused attention kernels never store the attention map, so the probe recomputes it from the query and key. Hugging Face passes key and value with batch 1 in some paths and SDPA broadcasts the batch dimension; SDPA's `enable_gqa` shares each key head across several query heads; SDPA's `is_causal` aligns the mask to the top left.

## Decision

The batch counted is `max(q.shape[0], k.shape[0])`, the batch the scores actually have. With fewer key heads than query heads the keys are repeated with `repeat_interleave` to the query's head count. Under `is_causal` query i sees keys 0..i. In the downsampled map the keys in each column bin are summed, so each pooled row stays a distribution.

## Consequences

The recomputed scores follow SDPA's batch broadcasting, key-head sharing and causal mask.

## Where

- sdk/src/tensorquill/probe.py
