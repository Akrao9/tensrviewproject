# Off rank 0 the records carry a null launch until a second read, made after the first step on a parked thread, returns

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Contract 2 set out the launch the records carry. On a rank other than 0, what `init` reads of the launch is provisional.

## Decision

Rank 0 carries its own launch at once. Elsewhere the second read (`LaunchRead`) starts at the end of the first step on a thread of its own, and until it returns the records carry null, never what `init` read (`_launch_for_records`). The thread starts at init, parked, so the end of the first step only lets it go; it reads the session's run through a weak reference and keeps no session alive.

## Consequences

Early records on other ranks may carry a null launch.

## Where

- sdk/src/tensorquill/capture.py
