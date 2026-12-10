# tracker.py imports nothing of the package at its top

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The module states, where it imports check_run_id, that it imports nothing of the package at its top.

## Decision

Package modules it needs (`manifest.check_run_id`, `manifest._pointing`) are imported inside the functions that use them.

## Consequences

A package import added at the top of tracker.py would break that rule.

## Where

- sdk/src/tensorquill/tracker.py
