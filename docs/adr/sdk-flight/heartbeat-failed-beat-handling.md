# A failed beat closes its client at once and keeps an error that carries no token

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A beat can fail with an error whose text came from gRPC; the heartbeat keeps it as last_error and may print it.

## Decision

On a failed beat the client is closed at once (_close_quietly), so its channel is closed now, not when the garbage collector gets to it, and the next beat reconnects. The error kept is a ConnectionClosedAtOnce when gRPC's text says the connection was closed at once, whose words name the endpoint and never the error's text; otherwise it is the error without its traceback and scrubbed of the token (_scrubbed).

## Consequences

Dropping the close leaves channels open until collection; keeping the raw error text could carry what the scrub removes.

## Where

- sdk/src/tensorquill/flight_heartbeat.py
