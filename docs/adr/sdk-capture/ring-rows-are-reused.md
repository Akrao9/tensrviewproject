# A ring row is zeroed before its first read of a step because it still holds an older step's values

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Ring rows are reused across blocks of steps.

## Decision

In the late update read, a row nothing was read into yet this step (`_ring_update_seen[-1]` false) is zeroed before the masked copy.

## Consequences

An older step's update sizes never appear on a newer record.

## Where

- sdk/src/tensorquill/capture.py
