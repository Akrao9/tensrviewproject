# One re-entrant lock per session guards the logged scalars and the mirror's choice, so an explicit value is never replaced by a mirrored one

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Every thread that logs writes the step in progress's scalars (`_pending_scalars`) and the newest step's (the last row of `_ring_scalars`); the scalar mirror chooses what it may write (`_write_scalars`, `mirror._take`). A signal handler that logs or closes runs on the thread that may hold the lock.

## Decision

They are read and written under one lock per session, re-entrant, made with the hand-over's lock, marks and take counts by `_new_scalars_locks`. A step's end swaps the pending row and counts the step under it (`_commit`). `_mirror_marks` (what the mirror stored where) is changed and read only under `_scalars_lock`.

## Consequences

An explicit value wins whatever the threads' order.

## Where

- sdk/src/tensorquill/capture.py
