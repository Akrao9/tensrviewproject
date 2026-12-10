# input_counts counts a record for a kind only where that kind's rule could judge it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`input_counts` gives `records` in `kind_checks`; a count that includes records the rule skips would claim history the rule does not have.

## Decision

A step the loss scaler skipped is no update history (RUST-12). A map with no entry its column holds is an absent key (WAVE_AJ_CONTRACT.md section 2; AQ5-D1, the author: "Python brought to Rust"), as `_weight_check` reads `weight_norms`. A skip only the caller reported counts for loss_scale only when the scaler was seen to apply that update (`_LossScale`). `data_hash` counts a drawn batch's hash, which an IterableDataset without `ids=` does not have. `resume_incomplete` judges a resume from a checkpoint manifest or from the loss scale (E3), so either counts as its input. `token_entropy` is not counted in `_InputCounts`: a record carries it only where the rule judged a router's share (`_RoutingEntropy.judged`), which needs the run's router sizes; the routing-entropy state counts those records, so the kind reads `checked` only where the rule judged something, and an entry it cannot read counts for nothing.

## Consequences

`records` and `enough_history` mean the same thing as the rule's own history.

## Where

- sdk/src/tensorquill/evidence_checks.py
- sdk/src/tensorquill/evidence_moe.py
