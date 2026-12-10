# What the judge withheld for unread rows is listed in a bounded share, the rest counted, the whole kept in the run status

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A rank whose rows were not read can carry many drifts not raised and steps not compared.

## Decision

A view lists at most NOT_RAISED_LISTED (5) drifts not raised and steps not compared, each with at most NOT_READ_ROWS_LISTED (3) of its rows; the rest are counted with their first and last step, and every one stays in the run's status (`replica`'s `not_raised` and `not_compared_unread`), as REPLICA_NOT_COMPARED_LISTED bounds the steps not compared. The comparison keeps, for a rank's rows whose extra_json was not read and whose typed spread is over the tolerance, the lowest UNREAD_SPREAD_STEPS_KEPT (20) steps with the parameters they put over (`_ReplicaObservations.unread_over`); the rest are counted (`not_raised_more`) with first and last step, so a rank whose every row was unread keeps a bounded share whatever its steps and parameters. The lowest steps are kept so what is kept is the same whatever order and chunks the rows came in. `not_raised_more` counts rows, while the listed entries count steps, so the two are summed apart.

## Consequences

Views and statuses stay bounded and deterministic for any number of unread rows.

## Where

- sdk/src/tensorquill/evidence_checks.py
- sdk/src/tensorquill/evidence_common.py
