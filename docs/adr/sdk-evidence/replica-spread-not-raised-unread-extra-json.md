# A gathered spread on a row whose extra_json was not read is not raised and the kind stays unavailable there

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The store's reader takes a gathered spread from `extra_json` over the typed column (`flight.row_to_record`), and a gathered spread's scope (launch, group) travels only in `extra_json`. When a row's `extra_json` could not be read (a store's `columns_not_read`), the spread read may not be the one the record held.

## Decision

Such a spread over the tolerance raises nothing. `_ReplicaDrift` keeps the steps of the first five (`NOT_RAISED_LISTED`) and the count and last step of every one, also past the first drift raised. `_ReplicaObservations` keeps them rank by rank (`_note_unread_over`): how many rows, their lowest and highest step, and the parameters at each of the rank's lowest `UNREAD_SPREAD_STEPS_KEPT` steps; their `over` is empty (`_over_tolerance`) and they are listed under `not_raised` (`not_raised_more` for rows past the steps kept). A legacy row (no observation) whose `extra_json` was not read is not judged (drift null) and marked `not_raised` when its typed spread is over. `RankJudge._ruled` adds the withheld steps to the `extra_json` unread entry. `replica_kind_check` keeps the kind `unavailable` with its own check and reason whatever the compared observations show, and `_fold_replica` marks such a rank as not compared there, not as one that sent no observation.

## Consequences

A drift is never reported from a spread that may not be the record's, and its absence is never read as agreement.

## Where

- sdk/src/tensorquill/evidence_rank.py
- sdk/src/tensorquill/evidence_replica.py
