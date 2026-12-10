# A hook's refusal reason is built once, lazily

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A refused hook still runs on every forward, and the reason text may format a user's exception or a shape.

## Decision

The reason is passed as a callable and built only when the problems list is still empty; for routers `fix` picks the fix `_refusal` names.

## Consequences

No per-forward formatting cost after a refusal.

## Where

- sdk/src/tensorquill/capture_routers.py
- sdk/src/tensorquill/capture_stats.py
