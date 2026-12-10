# How the cross-rank replica object is read from a status: not_made says why, and the view drops the whole withheld lists

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The judge hands the cross-rank comparison to the server's intake; an object over the intake's cap is not sent (`judge.py`, `_not_made`).

## Decision

A `replica` with `not_made` gives the reason `status_replica_not_made` with the judge's why. The view's copy of the object leaves out `not_raised` and `not_compared_unread`, the judge's whole lists of what an unread row held back: every one stays in the run's status, and the view says how many with the first few (`_withheld_summary`, under the kind's entry).

## Consequences

A view stays bounded however many rows were withheld.

## Where

- sdk/src/tensorquill/evidence_replica.py
