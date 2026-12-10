# close() and the exit close wait for the writer a bounded time, and what close() would say about late scalars waits for the writer to end

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A writer can be stuck in a hung sink. Before the atexit close existed, a script that ended without `close()` exited at once whatever its disk did. The exit-close budget was a decision put to the owner; lane FR-3's report has the figures.

## Decision

`close()` waits at most `CLOSE_SECONDS` (60 s) for the writer to take and write what is left; then capture is taken as stopped (no end marker) and `close()` returns. After a stop it waits at most `STOPPED_CLOSE_SECONDS` (1 s) for a writer that may be stuck in the sink. The `atexit` close (`_close_open_sessions`) has one budget, `EXIT_CLOSE_SECONDS` (10 s), for all the sessions still open at the interpreter's exit together, in place of `CLOSE_SECONDS` each: what each session's writer, beat file and stop notice may take there. A stream's own limits (the sender's `flight.CLOSE_TIMEOUT`, the heartbeat's last beat) come on top, as they do in `close()`. While `close()` runs, what `_no_step_for` would say is held in `_close_said` until the writer has ended, and said only if capture did not stop (lane AR-5); it is None at any other time.

## Consequences

10 s is the most the interpreter's exit can now wait on a hung disk, plus the stream's own limits. A warning about scalars left out at close is not given for a session whose capture stopped.

## Where

- sdk/src/tensorquill/capture.py
