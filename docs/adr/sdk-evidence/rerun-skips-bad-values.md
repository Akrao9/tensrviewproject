# The Rerun export skips a value it cannot read and never raises on it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

BUG-12 (probe parts). DET-16: a bool is no value, as the store's column refuses one. Probe records from before `entropy_share` carry `entropy` and `max_entropy` only.

## Decision

A part of the probe that is not what it should be is not logged and never raised on. A layer stat is read through `_finite`, so a bool is no value. For old probe records the entropy share is entropy over the log of all keys (`entropy / max_entropy`).

## Consequences

Held by sdk/tests/test_evidence_unreadable_fields.py and sdk/tests/test_lane_w3_detector_rules.py.

## Where

- sdk/src/tensorquill/evidence_rerun.py
