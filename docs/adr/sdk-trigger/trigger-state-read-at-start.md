# The trigger reads its state file when made, and writes nothing before the first look

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Bug DET-01 (Nov 18, 2026): both watchers tick before their first look, and a state file read only at that look was first written over with nothing fired.

## Decision

With a `state_path` given, the state file is read in the constructor. `_save` writes nothing before the first look: until then nothing has fired, been tried or ended, and the file read at the start is left as it was.

## Consequences

A restarted watcher does not fire again what fired before.

## Where

- sdk/src/tensorquill/trigger.py
