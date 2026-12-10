# An outage is said once on stderr, with dedicated lines for an older server and an undecodable batch

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A wrong token or address would otherwise stay silent until close(). A server of an older protocol cannot be helped by retrying until it is upgraded. The generic outage line would read a malformed batch as a server that is down.

## Decision

The first failure of an outage is said once (`_reported`); close() reports on its own. An `OlderServer` is said once per sender in place of the outage line, and the sender keeps retrying for when the server is upgraded. A `MalformedBatch` is said once per sender on a line of its own; `_reported` is left as it is, so a different outage later is still said once with the outage line; its retry, offset and counts are as for an outage.

## Consequences

At most one line per kind per outage reaches the training log.

## Where

- sdk/src/tensorquill/flight_sender.py
