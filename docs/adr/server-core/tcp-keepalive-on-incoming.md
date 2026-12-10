# TCP keep-alive is set on the incoming stream, not the tonic builder

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

tonic 0.14's serve_with_incoming_shutdown does not apply the builder's TCP options to connections from an incoming stream.

## Decision

The keep-alive (idle, interval, retries) is set on the TcpIncoming itself; TCP_NODELAY is left unset, as it was.

## Consequences

Moving the options to the builder would silently drop them.

## Where

- server/src/server.rs
