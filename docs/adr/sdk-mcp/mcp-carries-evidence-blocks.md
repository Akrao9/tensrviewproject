# The MCP answers carry the evidence's blocks an agent with only these tools could not otherwise see

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

L29, lane AD5, Nov 21, 2026. Sources: STEP_AND_EVIDENCE_CONTRACT.md section 1, CHECKPOINT_TENSOR_CONTRACT.md section 4, DETECTOR_RULES_CONTRACT.md parts 2, 3, 5, 6 and 7, WAVE_AF_CONTRACT.md section 2 (EV-03, EV-04), wave AD.

## Decision

EVIDENCE_BLOCKS are carried under the evidence's own key and in its shape, only where the evidence has them, and as the evidence caps them: one rank's evidence has `skipped_updates` and `checkpoint_tensors`, the all-ranks view `skipped_updates_by_rank` and `checkpoint_tensors_by_rank`; the four measurements (MEASUREMENT_BLOCKS: gradient_trend, attention_trends, update_trends, weight_jumps) are numbers with no threshold, which no rule reads; and the routing source (`moe_source`, a router's `form` and `point`). KIND_CHECK_KEYS are what `kinds` (names by value) leaves out of a kind's entry in `kind_checks`: the parameters a stall did not judge for want of their gradient, the replica observations' coverage, a router still in the state it started in (`moe_imbalance.starting_state`), the ranks' lists of parameters not judged (`stalled_weights.parameters_not_judged_by_rank`) and the modules an activation kind did not judge (`modules_not_judged`); and the entry's `note` only when it is the words for a rank with no peer, a kind's other notes not being carried.

## Consequences

An agent sees the checks a kind did not make without reading the evidence file itself.

## Where

- sdk/src/tensorquill/mcp_render.py
