# The incident command gets its payload from a temporary file on stdin, and its environment without NUL characters

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

No environment value can hold a NUL: the command would not start at all. A command that never reads its input must not block the watcher.

## Decision

Values put in the environment have NULs removed (one could come from a record's run ID, a kind or a path); the payload on standard input keeps every value as it is. Standard input is a temporary file, not a pipe.

## Consequences

A command always starts, and one that ignores stdin cannot block the watcher.

## Where

- sdk/src/tensorquill/trigger.py
