# routing_entropy_collapse: a router's entropy share against its own baseline, with first values borrowed from other rules

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

From `token_entropy` (`init(token_entropy=True)`). No kept capture holds token entropy.

## Decision

A router's share, its mean token entropy over ln(n_experts) (1.0 is uniform), at or below ENTROPY_COLLAPSE_RATIO (0.5) times its baseline on ENTROPY_SUSTAIN (3) of its records in a row. The baseline is the median of its last ENTROPY_WINDOW (50) unflagged records once ENTROPY_MIN_HISTORY (10) exist, and starts again at each attempt. A share above 1 by more than ENTROPY_ABOVE (1e-6, float32 rounding) is no entropy over the router's experts.

## Consequences

First values, not calibrated on this quantity: the ratio is the attention entropy share's (ATTN_COLLAPSE_RATIO), the windows moe_imbalance's (OVERLOAD_WINDOW, OVERLOAD_MIN_HISTORY) and the run the gradient rule's (SPIKE_SUSTAIN). Tried on a seeded collapse of a CPU toy router and on healthy CPU toys only (tests/test_routing_entropy_rule.py).

## Where

- sdk/src/tensorquill/evidence_common.py
- sdk/src/tensorquill/evidence_moe.py
