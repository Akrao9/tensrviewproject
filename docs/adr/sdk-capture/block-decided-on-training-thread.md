# A block's notes are decided on the training thread as it is queued; on the pinned path the transfer is launched before the ring changes

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The pinned path (`pinned_flush=True`) gathers on the training thread and settles on the writer (`_settle`).

## Decision

Router refusals are read on the training thread at the flush, so the block is decided as it is queued. On the pinned path, what the training thread and the hooks have produced so far (update and gradient reasons, system part, hook refusals, layer firsts) is taken as it is now and settled on the writer (`_settle`). The transfer is launched (`_launch`) before the ring's lists change below it, since it reads `_ring_update[0]`.

## Consequences

The writer settles a pinned block from what the training thread took at the flush, not from the session's later state.

## Where

- sdk/src/tensorquill/capture.py
