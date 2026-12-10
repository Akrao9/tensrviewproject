# _RING_LISTS and _NOTES_SAID name all that a hand-over to the writer changes, so that a hand-over set back restores them

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A hand-over of the ring to the writer (`_hand_over`) can be cut short (by a signal handler) and set back.

## Decision

`_RING_LISTS` lists the ring's lists, one entry per step in the ring, each as long as `_steps` once a step's commit has returned (`_commit`); with the step kept back (`_held`) and the scalar-only records not yet queued (`_RING_STATE`), they are all a hand-over changes on the training thread. `_NOTES_SAID` names the notes said once per session (why an update size or a gradient was not read, a refused router, ...), each the set of what a block already queued says; a hand-over that is set back sets them back too.

## Consequences

A new per-step ring list or a new once-said note must be added to these tuples, or a hand-over that is set back leaves it changed.

## Where

- sdk/src/tensorquill/capture.py
