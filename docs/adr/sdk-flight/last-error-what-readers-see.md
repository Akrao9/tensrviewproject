# last_error is set once per failure from its reading, and is frozen after the close's deadline except for the server's own word

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Readers of `last_error` run on other threads (a test, a close). From the close's deadline on, close() has read `last_error` to say why the file was not confirmed, and `tensorquill send` reads it after the close. In the CI nightly of Dec 8, 2026 an older server's reason became a closed connection's.

## Decision

What the failure is, is worked out first and set once, so a reader never sees the raw error that one of the readings replaces. From the close's deadline on, what a stream meets (a call the server has not answered, which the sender lets go of at the deadline, or a server shut down after the close returned) is no news and leaves `last_error` as the close read it. The server's own word on the stream (an older protocol, a batch it could not decode, a run ID refused for good) still replaces it.

## Consequences

The reason a send failed survives the close.

## Where

- sdk/src/tensorquill/flight_sender.py
