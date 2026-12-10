# A connection the server closed at once is read from gRPC's words as measured

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A tensorquill-server past its `--max-connections` cap closes a Flight connection before HTTP/2 begins; gRPC reports this only as text.

## Decision

_CLOSED_AT_ONCE_WORDS lists how gRPC words a connection the peer closed before HTTP/2 began, when every address failed that way ("failed to connect to all addresses"): "Socket closed", "Connection reset by peer", "Broken pipe", "End of TCP stream". Nothing listening at all, a server down, is "Connection refused" and is not among them.

## Consequences

Measured against a tensorquill-server at its cap with pyarrow 26.0.1 on macOS, Dec 4, 2026: "Socket closed" for the stream's put and "recvmsg:Connection reset by peer" for a heartbeat.

## Where

- sdk/src/tensorquill/flight_errors.py
