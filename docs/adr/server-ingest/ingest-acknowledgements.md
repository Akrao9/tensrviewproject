# How acknowledgements are owed, sent and counted

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

L4: until Nov 19, 2026 the highest offset of both streams was sent. Until Dec 5, 2026 a batch of another stream dropped the offset owed to the first, whose sender learnt of its rows only by sending them again. The sender keeps its own offset and resends from it after a reconnect.

## Decision

An offset is acknowledged only on the stream that sent it, and each open stream of the rank is owed its own; a stream that ended is owed nothing (`detach`). Rows held against the buffer by the proof count toward the flush threshold by size, with the buffered rows (decided Dec 5, 2026). If sending the acknowledgement fails (the sender may be gone), it is not an error and the acknowledged watermark is not moved.

## Consequences

No sender waits on another stream's rows. The tally never claims an acknowledgement no sender received.

## Where

- server/src/ingest.rs
- server/src/ingest/accept.rs
