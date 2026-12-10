# COLUMN_KINDS: which kinds a stored JSON-text column feeds, so an unread column makes exactly those kinds unavailable

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

When a JSON-text column (`flight.JSON_OBJECT_COLUMNS`) could not be read on a record (`flight.ColumnsNotRead`), the kinds it feeds are not judged on that record and the `columns_not_read` entry makes each `unavailable` (`_ColumnsUnread`).

## Decision

From `KIND_INPUTS`: `checkpoint` is in checkpoint_json, `data` in data_json, `cuda` and `nvml` in system_json, attention in probe_json. Since Dec 5, 2026 resume_lr_change reads checkpoint_json too: a load recorded inside an attempt decides where the rate is compared. `extra_json` holds every field with no column of its own: the replica observation and its launch (`replica_drift`), who skipped a step and whether the scaler applied it (`loss_scale_trouble`, and the steps `update_spike` and `stalled_weights` leave out), the clip calls (`update_spike`), the optimizer's ownership and the weights' dtypes (`stalled_weights`), the capture's words that a router, gradient, layer or update could not be read (`moe_refused`, `grads_not_read`, `layers_not_read`, `update_not_read`), which is why `moe_imbalance`, `starved_experts` and `grad_spike` are listed, a router's token entropy (`routing_entropy_collapse`) and a probe's block signatures (`replica_probe`, `replica_activation_mismatch`). It also holds what a typed column could not hold (`flight._row`): a layer's or router's field the struct has no place or type for, an entry that is not an object (`_structs`: `non_finite` reads every number of a layer, the activation kinds and `moe_imbalance` their own fields), a map entry `_SPLIT` refuses by its value's type or, on the sender's Arrow check, by its name (a lone surrogate) or an integer past the column's range (`grad_norms`, read by `non_finite`, `grad_spike`, `stalled_weights`; `update_rms`, `weight_norms`, `moe`, `moe_top_k`, `replica_spread`), a scalar the column holds only rounded or not at all (`_scalars`: an incident's logged values, no kind), and a whole value the column refuses (a bool, other text, an integer past a float: `ts`, `lr`, `grad_norm`, `grad_scale`, `data_wait`), which every rule already reads as absent (`_carried`, `_finite`), so no kind reads it there.

## Consequences

tests/test_column_kinds_proof.py holds the table to every golden record set and shared case.

## Where

- sdk/src/tensorquill/evidence_kinds.py
