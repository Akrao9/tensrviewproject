# init checks every option before it resolves the run or opens anything, and undoes what it opened on a later failure

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Resolving the run tells other ranks its ID; an `init` that is rejected should change nothing.

## Decision

Unknown TENSORQUILL_ environment variables are said before `enabled` is read, so a misspelt TENSORQUILL_DISABLED is said. `routers` given as any string but "auto" raises ValueError at once: it was taken for a mapping and raised AttributeError ('str' object has no attribute 'items') from deep inside `init`. A `sink` without callable `write` and `close` raises with the other options: a path given as `sink=` was taken, and capture then stopped on the writer thread at the first write, with an AttributeError. The explicit labels (project, group, name) are checked before anything is opened, and every check of the model and the options (`_plan_session`) runs before the run is resolved or anything is opened. What `init` opens afterwards (the default sink and its file, the run manifest, a rank's settings file, the stream to a server) is undone if a later step fails (`_undo`); a sink the caller passed in is never closed there. From the run ID check on, the run ID is None or a string: a `Path` is its text, anything else raises (AO-04), as does one that could name a file outside the output folder (BUG-06); a run ID TensorQuill was not given (environment, tracker, launcher) is fitted with a warning instead (`fit_run_id`, BUG-06). With no records file (the default one could not be opened) no stream is attached, since the sender tails that file and there is nothing to stream.

## Consequences

A rejected init leaves no file, manifest or stream behind and tells no other rank a run ID.

## Where

- sdk/src/tensorquill/capture.py
