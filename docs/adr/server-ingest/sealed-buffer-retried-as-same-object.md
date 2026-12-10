# A buffer whose write failed is written again as the same object before any row is added

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A write that failed may have stored its object anyway (a timeout after the store committed it).

## Decision

No row is added to a sealed scalars buffer until it is stored: the retry is the same object under the same name, which meets the stored one.

## Consequences

No second object over the same seq range is made.

## Where

- server/src/ingest/accept.rs
