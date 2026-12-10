# A Session makes every check before it changes anything, and undoes what it changed if a later part fails

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A session that fails part-way would otherwise leave hooks, patches, threads or a cleared end marker behind. The beat-file name and the late clearing of the end marker are fixes from AUDIT B-21.

## Decision

Every check is made first, with nothing changed (`_plan_session`; `init` has made them already). Everything up to `_install` changes nothing outside the object; what follows does, and each change appends its undo, so a session that is not made leaves nothing behind. The beat file is held in `beat_file`, not `beat`, because the undo for the stream's heartbeat closes over the name `beat`. The end marker is cleared last, once nothing is left that can fail, so a failed init leaves it.

## Consequences

A failed `init` leaves the process and the records file as they were.

## Where

- sdk/src/tensorquill/capture.py
