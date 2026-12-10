# A plain-http S3 endpoint needs aws_allow_http, read as object_store reads it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

object_store reads aws_allow_http as true for 1, true, on, yes, y in any case.

## Decision

The server's check accepts exactly those values, so it agrees with the library on whether plain http is allowed.

## Consequences

None.

## Where

- server/src/storage.rs
