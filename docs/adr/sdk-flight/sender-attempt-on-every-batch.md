# Every batch names the sending process's attempt (sender_attempt), and the first connection waits for it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Contract 1: which attempt owns a rank is decided by claims. The server must tell a claim by the process that sends the stream from backlog rows of an earlier attempt in the same file.

## Decision

The attempt of the session whose process sends this stream is set by the session as it starts (`capture.Session`), and every batch names it as `sender_attempt`. `attach` makes the first connection wait for it, `FIRST_BEAT_HOLD_SECONDS` at most (the run loop waits for the heartbeat that names the attempt and for the session to name it to the sender, a moment at most), so the first batch names it too.

## Consequences

A new attempt is known to the server from its stream's first batch even with heartbeats off.

## Where

- sdk/src/tensorquill/flight_sender.py
