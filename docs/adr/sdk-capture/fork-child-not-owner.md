# A forked child inherits the session but not its writer; the records file and end marker stay the parent's

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

SDK-07. A child forked from the process that made the session inherits the session object but not its writer thread.

## Decision

The session keeps the pid that made it (`_pid`), and `close` in another process leaves the records file and its end marker to the parent.

## Consequences

A forked worker's close never writes or ends the parent's file.

## Where

- sdk/src/tensorquill/capture.py
