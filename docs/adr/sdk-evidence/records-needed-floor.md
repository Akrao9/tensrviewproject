# records_needed: one definition for every kind, a floor and not a promise

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`records` counts the records that carried a kind's input (as `input_counts` counts them); `enough_history` is `records >= records_needed`.

## Decision

For each rule of a kind, take the fewest records it can report an incident on; the kind needs the largest of those, since from then on every one of its rules could have fired. A kind with one rule and no warm-up needs 1. Per kind: moe_imbalance: share (top-1, top-2) 1, collapse (top-k >= 3, during warm-up) 1, diversity drop (top-k >= 3) OVERLOAD_MIN_HISTORY earlier samples and the one judged; starved_experts: a full window (`starve_window`, STARVE_WINDOW); grad_spike: the total, SPIKE_MIN_HISTORY earlier norms and the one judged (11), one parameter, SPIKE_MIN_HISTORY then SPIKE_SUSTAIN in a row; update_spike: one record to compare the first with, `update_window` (UPDATE_WINDOW) changes for the first baseline, and the one judged; stalled_weights: STALL_STEPS checks in a row; loss_scale_trouble: a scale below the floor 1, or SCALE_SKIP_RUN consecutive scaler-confirmed skips; data_stalled: no batch, DATA_STALL_STEPS (3) in a row, or the same batch and DATA_STALL_STEPS repeats; epoch_order_repeated: the shortest repeatable pass has two different batches and the next pass must match both; activation_spike: ACT_MIN_HISTORY earlier and the one judged; activation_drift: ACT_DRIFT_NEEDS (rules contract part 2); dead_activations: ACT_WINDOW as baseline and ACT_RECENT more; the attention kinds: ATTN_MIN_HISTORY probes as baseline, then ATTN_SUSTAIN in a row; memory_growth: MEMORY_GROWTH_READINGS rising readings; hardware_errors: an Xid 1, an ECC count above the attempt's first reading 2; input_starvation: the share, one INPUT_WINDOW (20), the rise, the first full window and one more step; routing_entropy_collapse: ENTROPY_MIN_HISTORY then ENTROPY_SUSTAIN in a row; every other kind 1 (one-record rules, or comparisons with earlier attempts, which the count leaves out once replaced). A router still in its starting state (rules contract part 3) is said by its flagged samples, not by the count, since its records may be past the need. In the all-ranks summary, "reported by a faster rule" applies only to incidents on ranks short of history, and on ranks still warming up "checked" is said not to be a verdict yet.

## Consequences

This is a floor: a rule may count fewer (a parameter, module or router seen on fewer records; non-finite totals and skipped steps left out; memory, hardware and data-wait rules restart each attempt; an epoch must end first; a starved expert also needs enough tokens). `enough_history` false means the slowest rule cannot have fired; true means the count reached its need. A kind can report earlier through a faster rule. sdk/tests/test_kind_checks.py holds the table to counts worked out by hand.

## Where

- sdk/src/tensorquill/evidence_all_ranks.py
- sdk/src/tensorquill/evidence_checks.py
- sdk/src/tensorquill/evidence_kinds.py
