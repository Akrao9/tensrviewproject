# With no token given or in the environment, the token a local serve keeps is read again at every stream

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`serve` on loopback writes a senders' token to a private file per port (`served_token`); it can be written or replaced after a sender started.

## Decision

When no token is given and none is in the environment, the sender reads the one a `serve` of this user keeps for the port, on loopback, again at each stream.

## Consequences

A sender started before `serve`, or kept across a restart of `serve`, uses the current token.

## Where

- sdk/src/tensorquill/flight_sender.py
