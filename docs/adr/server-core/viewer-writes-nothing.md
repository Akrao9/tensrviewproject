# A viewer serves reads only and writes nothing, not even the store folder

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The owner's decision of Nov 29: --http-listen without --listen and without --records is a viewer.

## Decision

A viewer binds no Flight port, takes no ingest lock and writes nothing to the store (not even its folder), so an ingest server started beside it, before or after, takes the store at once; its port in use is the page's one line (D20). A local store folder not made yet is read where it will be and never made; until an ingest server makes it, the read API answers its runs as none and /healthz 503 (store_unavailable, "the store's root holds no store.json: it was moved, deleted or wiped"), with a line on standard error for such a request. A Flight listener beyond loopback with a token and no TLS is said once, never refused.

## Consequences

Viewers and an ingest server can share one store in any start order.

## Where

- server/src/main.rs
