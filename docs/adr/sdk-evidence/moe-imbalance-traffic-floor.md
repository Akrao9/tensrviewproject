# moe_imbalance passes over a top-1 or top-2 router's step only when it is too small for the normal picture and uniform routing crosses its threshold too often

Status: accepted. Dec 13, 2026.

## Context

`moe_imbalance` judges a top-1 or top-2 router's step against a share threshold `max(0.35, 1.5/n, 1/n + 3 sqrt(p (1 - p) / A))` (`effective_overload_threshold`, `p = 1/n`, `A` assignments): an even share plus three standard deviations, or more. It claims that uniform routing crosses it rarely, at about the 0.135% tail of three standard deviations. With few assignments an expert's count is far from normal and the claim fails. The CPU validation campaign of Dec 12, 2026 (`sdk/examples/validate_detectors.py`, case 15-boundary-small-tokens: one sequence of 8 tokens a step, top-2 of 8 experts, 16 assignments) flagged a healthy router: the threshold was 0.373 and one expert taking 6 of 8 tokens is 0.375. A simulation of uniform top-2 routing over 8 experts flagged about 3% of steps at 8 and at 16 assignments.

Two versions were tried on CPU and not kept. A floor of `9 (n - 1)` assignments alone, where an expert's mean count is three standard deviations above zero, over-reached for many experts: there the threshold in force is the flat 0.35, far above the spread, and the rule before the fix flagged no uniformly routed step with 32, 64 or 128 experts at 34, 70 or 142 assignments, all well under 279, 567 and 1,143. The exact chance alone over-reached for few experts: with 4 experts at top-1 the threshold is only 1.5 times an even share at any count, so the chance stays above the limit up to 154 assignments, and a router that sent all 100 of its assignments to one expert was not judged.

## Decision

A top-1 or top-2 router's step is passed over only when both hold (`imbalance_step_judged`):
- it holds fewer than `9 (n - 1)` assignments, where the normal picture the threshold is built on does not hold (`A p < 3 sqrt(A p (1 - p))`);
- and the chance that uniform routing gives some expert a share above the step's threshold, `n` times the exact binomial tail of one expert's count (`Binomial(A / k, k / n)` from the first count over `threshold * A`; `uniform_crossing_chance`), is above `UNIFORM_CROSSING_LIMIT`, the normal tail at three standard deviations (0.135%).

The first says where small counts begin. The second reads the threshold of the step, the option `overload_threshold` included, and keeps the steps whose threshold chance cannot reach. Both come from the rule's own statistic and from no case. Top-k routers of three or more are always judged: they are judged by a diversity drop against their own past (`moe-overload-diversity-drop.md`), not against uniform routing.

A step passed over marks no expert overloaded or dead, does not join a window and is skipped by the starting-state count; its diversity is still recorded. The steps passed over are named in a `not_checked` entry `imbalance_traffic`, in the vocabulary of `starve_traffic` (`starved_experts`), with each router's count of such steps, the fewest and most assignments among them and the first such step:
- coverage `none`, with `kinds: ["moe_imbalance"]` (the kind `unavailable`), when no step of any router was judged;
- otherwise coverage `partial`, with the kind `checked` and the routers under `routers_not_judged`.

As every `not_checked` entry does, it makes the run `degraded`, even for one short step. The exact chance is not monotone in `A` at a few small counts: with 8 experts at top-2, 26 assignments are judged and 28 are not.

## Consequences

At the default threshold the largest counts passed over are 28 assignments for 8 experts at top-2, 37 at top-1, 14 for 32 experts at top-1, 8 for 128 and 26 for 4 experts at top-1. The recorded Granite captures (top-8), `sdk/examples/toy_moe.py`, the shared cases and every golden file are judged as before. Test fixtures of 4 tokens over 4 experts and 20 over 4 were given more tokens.

## Where

- sdk/src/tensorquill/evidence_moe.py
- sdk/src/tensorquill/evidence_rank.py
- sdk/src/tensorquill/evidence_all_ranks.py
- server/ui/js/logic/checked.js
