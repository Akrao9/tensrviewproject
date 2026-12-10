# One atexit function closes every session still open, newest first, within EXIT_CLOSE_SECONDS

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A script that ends without `session.close()` would leave its file without an end marker, reading as cut off. Provenance: WAVE_AS_CONTRACT.md section 9, the sidecar contract's Q3 b.

## Decision

One `atexit` function, registered at the first session, closes every session still open when the interpreter exits, newest first, through `close()` and so within its own limits, with `EXIT_CLOSE_SECONDS` (10 s) for all of them together in place of `CLOSE_SECONDS` each; a stream's own limits (the sender's `CLOSE_TIMEOUT`, the heartbeat's last beat) come on top. A second Ctrl-C ends it. It wraps nothing: not `sys.exit`, not `sys.excepthook`. An exception that ended the script is read from `sys.last_exc` (Python 3.12 and later) or `sys.last_value` (3.10 and 3.11, where `sys.last_exc` does not exist), which the interpreter sets when it prints an uncaught exception, before `atexit` runs; the outcome is then `raised`, with its type. `sys.exit()` sets neither: it reads `closed`. In a process forked from the one that made a session, that session is passed by: its file and stream are the parent's.

## Consequences

Shown on an arm64 Mac on Nov 28, 2026, with Python 3.12.3 (both set when `atexit` runs, and a thread can still be started there) and 3.9.6 (`sys.last_value` set); 3.10 and 3.11 were not run. Python 3.12.0 to 3.12.2 refuse to start a thread inside an `atexit` function (reported by projects that hit it, not run here): the stop notice is then written on the exiting thread (`_bounded`), and a stream that has to be opened again during this close cannot be, so its end is not sent and the server reads a dropped stream. Limits: `sys.last_exc`/`last_value` can be left over from something else (an interactive session's earlier error, pytest after a failed test), which then reads as `raised`; nothing runs on SIGKILL, `os._exit`, or a SIGTERM with no handler.

## Where

- sdk/src/tensorquill/capture.py
