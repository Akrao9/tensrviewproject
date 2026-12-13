# moe_imbalance judges a router's step only when it holds at least 9 (experts - 1) assignments

Status: accepted. Dec 13, 2026.

## Context

Every rule of `moe_imbalance` reads a step's expert shares against the spread uniform routing gives them, bounded at the mean plus three standard deviations: the share threshold `max(0.35, 1.5/n, 1/n + 3 sqrt(p (1 - p) / A))` for top-1 and top-2 routers (`effective_overload_threshold`), and the collapse threshold of the top-k warm-up. With `A` assignments and `p = 1/n`, an expert's count has mean `A p` and standard deviation `sqrt(A p (1 - p))`. At small `A` that count is cut at zero and its upper tail is much heavier than three standard deviations say. The CPU validation campaign of Dec 12, 2026 (`sdk/examples/validate_detectors.py`, case 15-boundary-small-tokens: one sequence of 8 tokens a step, top-2 of 8 experts, 16 assignments) flagged a healthy router: the threshold was 0.373 and one expert taking 6 of 8 tokens is 0.375. A simulation of uniform top-2 routing over 8 experts (CPU, Dec 12, 2026; 20,000 steps each) flagged about 3% of steps at 8 and at 16 assignments, 0.02% at 32 and none at 64 or more.

## Decision

A step is judged only when the mean of an expert's count is at least three of its standard deviations above zero: `A p >= 3 sqrt(A p (1 - p))`, that is `A >= 9 (1 - p) / p = 9 (n - 1)` (`imbalance_assignments_needed`; 63 for 8 experts, 279 for 32, 1,143 for 128). The floor comes from the statistic the rule already uses and from no case. Under it a router's step marks no expert overloaded or dead, does not join the top-k window and is skipped by the starting-state count; its diversity is still recorded. The steps passed over are named in a `not_checked` entry `imbalance_traffic` with each router's count of such steps, its floor and the first such step, in the vocabulary of `starve_traffic` (`starved_experts`): coverage `none` with `kinds: ["moe_imbalance"]` (the kind `unavailable`, the run `degraded`) when no step of any router was judged, else `partial`, with the kind `checked` and the routers under `routers_not_judged`. The floor is the same for top-k routers, whose per-token draws without replacement spread less than independent ones, so it is the safer side there.

## Consequences

The recorded Granite captures (24 routers of 32 experts at top-8, 8,192 assignments a step), `sdk/examples/toy_moe.py` (256 a step over 8 experts) and every golden file and shared case are judged exactly as before. Small test fixtures (4 tokens over 4 experts, 32 assignments over 8) fell under the floor and were given more tokens. A router that sees one short sequence a step is not judged for imbalance; its evidence says so instead of reading checked and clean.

## Where

- sdk/src/tensorquill/evidence_moe.py
- sdk/src/tensorquill/evidence_rank.py
- sdk/src/tensorquill/evidence_all_ranks.py
- server/ui/js/logic/checked.js
