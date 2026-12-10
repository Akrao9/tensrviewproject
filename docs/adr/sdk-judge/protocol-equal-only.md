# serve starts only a server binary whose protocol number equals PROTOCOL

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`PROTOCOL` here and in `server/src/main.rs` go up together whenever what one side reads, takes or prints changes in a way the other would get wrong. It is 8 since Dec 5, 2026: the upload proof (batch metadata version 3, the record's hash and place, the ledger, seven verdict counts in the acknowledgement).

## Decision

`tensorquill-server protocol` must print exactly `PROTOCOL` for `serve` to start the binary; only the same number is taken, and a larger one is a newer binary, refused too.

## Consequences

A sender of this package sends metadata version 3, which a binary of protocol 7 refuses, so an older binary cannot be used with this SDK.

## Where

- sdk/src/tensorquill/judge.py
