# The mirror's install lock guards install and removal only, and wrappers are put back newest first

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Wrappers are shared by every mirroring session: installed by the first and removed when the last closes or stops.

## Decision

`mirror._lock` (an RLock) is taken only by `watch` and `unwatch`, never on a tracker's call: `_tee` and `_record` read `_sessions` without it. On removal the patches are walked in reverse (newest first), restoring a name only when it still holds our wrapper, so stacked wrappers of one name unwind to the original.

## Consequences

No tracker call takes the install lock; stacked wrappers of one name unwind in order.

## Where

- sdk/src/tensorquill/mirror.py
