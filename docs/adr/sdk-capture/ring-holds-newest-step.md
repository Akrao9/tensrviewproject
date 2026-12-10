# A full ring is written at once except its newest step, which is kept back until the next step ends, a flush or close

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Some values for a step arrive after it ended: a save right after it (`_record_manifest`), the update of an optimizer that steps after the lead (`_after_optimizer_step`), a follower's weight check or gradient read.

## Decision

When the ring fills, every step but the newest is written at once; the newest is kept back (`_hold_newest`, `_held`) until the next step ends, a flush or close, so what arrives for it after it ended is written on its own record. It stays in the ring as its only row, at row 0, with its Python entries as they were (logged tensors still on the device; on the pinned path read again only if they change) and its update row on the device for a follower's update. A held one-step ring (`every=1`) puts no block when it is held: its scalar-only records wait for the release, on both the blocking and the pinned path, and on the pinned path its flush is queued with its release (`_settle_release`) so the queue counts one block a step.

## Consequences

A run that hangs or is killed in the next step has one step fewer on disk, never a whole block fewer.

## Where

- sdk/src/tensorquill/capture.py
