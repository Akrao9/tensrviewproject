# Some not_checked entries leave their kinds checked because only part of the judgments were missed

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Sources: WAVE_AE_CONTRACT.md section 1 (with the author's second word).

## Decision

`_PARTIAL_CHECKS`: `clip_groups` names `update_spike`, whose pairs that needed no split were judged; `token_entropy` names `routing_entropy_collapse`, whose routers read were judged (`routers_read`); `zero_lr` (since Dec 13, 2026) names `stalled_weights`, whose weight checks with a positive learning rate were judged (`judged`; stalled-weights-zero-learning-rate.md). Such an entry leaves the kind `checked`. With no pair compared the reason must make clear that zero were judged ("none of the comparisons of update_spike was made, so nothing was judged"), and the kind is `unavailable`.

## Consequences

A partly judged kind is not reported as unavailable, and a kind with nothing judged is never reported as checked.

## Where

- sdk/src/tensorquill/evidence_checks.py
- sdk/src/tensorquill/evidence_gradients.py
