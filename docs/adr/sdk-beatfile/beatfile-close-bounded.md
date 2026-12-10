# The beat file's close() waits for its thread at most CLOSE_JOIN_SECONDS (2 s)

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`flight.Heartbeat.close` bounds its wait the same way, and `Session.close` gives the beat file less when its own close budget has less left. A write can hang on a hung disk.

## Decision

`close()` joins the thread for at most `min(timeout, CLOSE_JOIN_SECONDS)`, 2.0 s, and then goes on. The thread is a daemon and holds nothing, so leaving it behind costs nothing.

## Consequences

A write stuck on a hung disk does not hold `close()` past 2 s, nor the process at exit.

## Where

- sdk/src/tensorquill/beatfile.py
