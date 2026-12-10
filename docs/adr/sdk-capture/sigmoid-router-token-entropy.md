# A sigmoid-scored router's token entropy is the entropy of its normalised sigmoid scores

Status: accepted. Dec 10, 2026.

## Context

`token_entropy=True` recorded, for every router read from its logits, the entropy of softmax(logits). DeepSeek-V3's router (transformers' `DeepseekV3TopkRouter`, read in 5.23.0) does not route by a softmax: `scores = sigmoid(router_logits)`, the choice adds `e_score_correction_bias` and a group limit to those scores, and the weights are the chosen experts' scores divided by their sum (`norm_topk_prob`). The DeepSeek-V3 technical report (arXiv 2412.19437, section 2.1.2) defines the affinity `s_i = sigmoid(u^T e_i)`, the gate `g_i = s_i / sum of s_j` over the chosen experts only, and, for its complementary sequence-wise balance loss, the normalised affinity `s'_i = s_i / sum of s_j` over all routed experts. The softmax of the raw logits is none of these.

## Decision

A router given `scoring="sigmoid"` records the entropy of `p_e = sigmoid(l_e) / sum of sigmoid(l_e')` over all its experts: the report's `s'`, a per-token distribution the model itself defines, whose restriction to the chosen experts, renormalised, is the model's gate. The gate `g` itself was not taken: it lives on the top-k experts only, so its entropy is bounded by ln(top_k) and needs the choice, which depends on the bias and the group limit, while `routing_entropy_collapse` judges a share of ln(n_experts). The bias is left out, as the report leaves it out of the weights and of `s'`.

Carried as a field of `Router` (`scoring`, "softmax" or "sigmoid", checked at `init`) and of the registry's `Entry` (DeepSeek-V3 is "sigmoid"); not in the registry's `(n_experts, top_k, form)` tuple, which callers unpack. The hook reads it once when it is made, so the formula is fixed per router and each traces once. The entropy is taken as `H = logsumexp(u) - sum of p_e u_e` with `y = logsigmoid(l)` shifted by its row's maximum, `u = y - max(y)` (`p` is the softmax of `y`, which the shift does not change): at 256 experts and one token this was within 4.1e-7 of a float64 computation of the definition, where `-sum of p_e log p_e` was within 2.5e-6 (CPU, PyTorch 2.15.0 and 2.6.0). The shift is not optional: without it float32 rounds `logsumexp(y)` once the logits reach about -1e3, and a router whose every logit is -1e4, whose scores are exactly uniform, read a mean of 1.19 at 64 experts (share 0.29 of ln 64) and raised a false `routing_entropy_collapse`; -1e30 read 6.3e31 and -1e5 +- 1 a negative mean (reviewer's measurement, Dec 10, 2026). With it both terms are at least 0, so H is never negative, and a uniform row reads ln(n) in float32, within the rule's `ENTROPY_ABOVE`.

`z_loss` (the squared logsumexp of the logits) is a softmax quantity: a sigmoid router's entry omits it, its buffer slot holds 0, and the entry carries `"scoring": "sigmoid"`. A softmax entry carries no `scoring` key, so records written before are read as softmax, and golden files of softmax routers are unchanged.

## Consequences

Such a share falls only as the losing experts' scores go to 0, not as the winners' saturate: on an 8-expert toy a bias collapse onto two experts was raised, a gate scaled 100-fold was not. A DeepSeek-V3 series that spans an upgrade changes meaning at it (BREAKING.md). A router given by hand that scores with a sigmoid must be given `scoring="sigmoid"`; nothing infers it. A `logits=` that finds the sigmoid scores instead of the logits would read near uniform whatever the router does (at 64 experts, scores of 0.999 on one expert and 0.001 on the rest, a collapse, read a share of 0.9997), so such a router is refused, as a softmax router whose output reads as probabilities is, when every token's row of a step of at least 32 tokens has all its values within [0, 1] and is not constant: the hook counts those rows in the slot the softmax guard uses, fixed-size and in place. One row cannot tell scores from logits that happen to lie there; 32 tokens all within [0, 1] are the evidence. A constant row is left out because it reads uniform whatever its value, so a gate whose weights start at 0 is read. Logits that truly lie within [0, 1] are refused with the scores: on that step their share is at least 0.974 at 2 experts, above any collapse the rule flags, but the refusal holds for the session, so a router whose logits start centred on 0.5 at a spread of 0.1 or less is not read later either (500 steps of 32 tokens, CPU). Bias-free gates, as DeepSeek-V3's is, are centred on 0, where none was refused. A step under 32 tokens never refuses.

## Where

- sdk/src/tensorquill/capture_routers.py (`Router.scoring`, `_token_entropy`, `_entropy_entry`, `_check_router`)
- sdk/src/tensorquill/router_registry.py (`Entry.scoring`)
- sdk/src/tensorquill/capture_options.py, sdk/src/tensorquill/capture.py (`_entropy_entries`), sdk/src/tensorquill/mcp_series.py
- sdk/tests/test_token_entropy_sigmoid.py
