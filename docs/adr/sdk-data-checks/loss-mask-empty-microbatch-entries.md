# A loss_mask_empty incident's microbatch entries are copies and name their dataset only where it is unambiguous

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

(An incident copies what it keeps of a record, so a later change of the record cannot change it) The `RankJudge` keeps an incident past the feed that made it; a caller may mutate the record's lists afterwards (`test_rank_judge`). (The step-level dataset revision names a loss_mask_empty offender only on a single-microbatch step) Older captures had only a step-level dataset, the last one observed in the step, not one per microbatch.

## Decision

(An incident copies what it keeps of a record, so a later change of the record cannot change it) A `loss_mask_empty` microbatch entry (`_empty_microbatches`)'s `ref` is stored as `copy.deepcopy(dict(ref_raw))`, never as the record's own mapping. (The step-level dataset revision names a loss_mask_empty offender only on a single-microbatch step) In `_apply_offending_dataset`, the offenders' own revision is given as `dataset_revision` when there is one, every offender was retained and each carries it; several are listed as `dataset_revisions`; only when no offender carries one is the step-level `dataset_revision` given, and only when the step drew exactly one batch.

## Consequences

(An incident copies what it keeps of a record, so a later change of the record cannot change it) Incidents stay as judged whatever the caller does to its records later. (The step-level dataset revision names a loss_mask_empty offender only on a single-microbatch step) On a step of several microbatches with an older capture, no dataset revision is named rather than a possibly wrong one.

## Where

- sdk/src/tensorquill/data_checks.py
