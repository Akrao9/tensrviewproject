# Values the sender controls are bounded before they cost memory or refuse data

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A heartbeat's stack, a run manifest and a batch's claimed line count are the sender's word.

## Decision

A stack is kept only as a JSON object of bounded size, since it goes into the status file as it came. The run manifest is stored after the rows, which matter more, and a manifest that cannot be stored never refuses a batch; raw manifest text over four times MANIFEST_MAX_BYTES (generous headroom for whitespace) is rejected before it is parsed into a tree. A member's claimed `lines` is checked (each of 0..lines once) without building a list of that size.

## Consequences

A hostile or broken sender cannot make the server allocate in proportion to a number it claims.

## Where

- server/src/ingest/service.rs
- server/src/ingest/stream.rs
- server/src/proof.rs
