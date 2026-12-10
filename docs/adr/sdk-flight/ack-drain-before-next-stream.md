# A failed stream waits up to ACK_DRAIN_SECONDS for its ack reader before the next stream chooses where it starts

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

In the writing loop, the ack reader returning is how a stream the server ended shows up; the server's status (such as "ingest buffer full") is raised by `writer.close()`, not by a write. The server can send a last answer (an ack, or a refusal's range, RS10) before the status that ends the stream.

## Decision

When a stream fails, after its call is ended the sender waits at most `ACK_DRAIN_SECONDS` (1.0 s) for its ack reader to finish, so the answers sent before the status are taken first, before the next stream chooses where it starts.

## Consequences

A last ack or refusal is not lost to a restart, so the next stream does not resend bytes the server already confirmed or refused.

## Where

- sdk/src/tensorquill/flight_sender.py
