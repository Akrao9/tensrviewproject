# A sender for a rank or world size over the server's limit sends nothing and starts no thread

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lane AR-7: the server refuses such a rank or world size.

## Decision

Nothing is sent, no thread is started and no connection is made; it is said once, at the call that made the sender (`_said_from` frames above `__init__`). The attempt is not checked here: it is on the file's lines, each checked as it is read.

## Consequences

close() returns False at once. Also stated in sdk/README.md (a rank of 100,000 or more).

## Where

- sdk/src/tensorquill/flight_sender.py
