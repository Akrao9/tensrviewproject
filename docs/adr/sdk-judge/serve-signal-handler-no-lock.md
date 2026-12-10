# serve's signal handler takes no lock: it notes the signal and SIGTERMs the server, and a thread sets the stop event

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Python runs a signal handler in the main thread between two of its steps, which may be inside `stop.wait()` while it holds the Event's lock; `stop.set()` in the handler then waits for that lock forever, before the server is sent SIGTERM. A serve whose main thread had been blocked for hours in a lock acquire inside this handler was found on macOS on Nov 30, 2026; a Linux CI run the same day saw a SIGTERM'd serve not end within 60 s.

## Decision

The handler appends the signal number to a list and sends SIGTERM to the child; `Popen.poll` and `send_signal` take their lock without waiting. `stop` is set by `_stop_on_signal`'s thread.

## Consequences

The handler cannot wait on a lock the interrupted main thread holds.

## Where

- sdk/src/tensorquill/judge.py
