# How a DoPut stream's ending is decided: clean close, dropped connection, panic, and the rank's end

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A stream can end by half-close, a closed connection, an error, or a panic in its task (lane AR-4: a panic there once skipped the clean-up). The rank's end message is set out in section 9 of the folder route's page.

## Decision

The end message counts only once the request has ended without error and the rank's rows are stored; on any error before that the stream is no end. When the request ended with no error, the response ends once no sender of it is left (this task's and the rank buffer's), and how it ended decides: polled to its end, the stream ended as it ended; dropped, it is a stream whose connection closed, as one ending in error, unless it carried the rank's end, which only the sender sends and which counts once its rows are stored. Whether the response is open is read as the line is written and means no more than that: a client that resets its call (a passed deadline) has its response dropped by the transport on another task, so it can be written as open or closed, and one written open may close a moment later. A panic anywhere in the stream's task, the decode included, is caught, so the clean-up runs as for an error and the client's call ends; the panic hook has printed it. Catching is sound (`AssertUnwindSafe`): the only thing left half changed is the rank's buffer, which `HeldBuffer` set back to what a restart leaves as the panic unwound, before its lock was let go; the stream, decoder and call are dropped; the mutexes the clean-up takes are taken whether poisoned or not, each held only for one change of a map that a stop at any point leaves whole. The INTERNAL status is sent first, so nothing below can keep the call open, not even a clean-up that panics. When a stream fails, the transport's own errors under the status (hyper's, then h2's or the socket's) are listed, leaving out one whose words already hold the status's whole message, since a status can wrap another.

## Consequences

A panicking stream ends its call and leaves the rank as a restart would; server/src/ingest/stream_panic_tests.rs holds this.

## Where

- server/src/ingest/service.rs
- server/src/ingest/stream.rs
