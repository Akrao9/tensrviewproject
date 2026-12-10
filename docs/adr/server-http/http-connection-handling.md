# How connections are timed out, closed and refused

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A client that reads nothing still has its kernel take a few bytes at a time through zero-window probes: 80 bytes in 5 s, measured on a Mac on Nov 28, 2026. hyper may be waiting to write (to a client that takes nothing), not to read. hyper's own rule on a read EOF would drop an answer owed. At capacity the listener answers new connections with a refusal, keeping at most `REFUSALS_AT_ONCE` refusals at once.

## Decision

Progress is counted only when acknowledged bytes (written minus the send queue) grow by a whole `PROGRESS_BYTES`. On close, both the read and the write waker are woken, so hyper finds the connection gone at once rather than when the socket next takes a byte. When the client closes its side while a request is in progress or a head is read that the service has not begun (pipelined, or in hyper's buffer), the EOF is held and hyper is told once every answer owed is written. After writing the refusal and shutting down, what the client sends before it reads the answer is read, so the close is not a reset. When too many refusals are open, room is made by the oldest whose request is not health's; else by the oldest that has sent nothing or whose head only begins as health's; a whole `/healthz` head being answered is never displaced, so a health check gets its place and keeps it. On an accept error (out of descriptors, or the peer gone before it was taken) the loop sleeps 50 ms, as axum's own listener does, so it does not spin.

## Consequences

A client that reads nothing is timed out despite zero-window probes. Answers to pipelined requests are not lost to a half-close, and closed connections are freed promptly. Health checks work under overload; clients see the refusal instead of a reset.

## Where

- server/src/http/connection.rs
- server/src/http/listener.rs
