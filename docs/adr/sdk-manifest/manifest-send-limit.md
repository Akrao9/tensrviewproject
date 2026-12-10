# A manifest sent on a stream is at most 60,000 bytes of JSON text, below the server's 64 KiB

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The server stores no manifest over 64 KiB (`MANIFEST_MAX_BYTES` in `server/src/ingest.rs`), and the SDK and server write numbers a little differently, so the same manifest's text can differ in length between them.

## Decision

`MANIFEST_SEND_BYTES = 60_000`, below the server's limit.

## Consequences

The limit the SDK sends under stays below the limit the server stores under.

## Where

- sdk/src/tensorquill/manifest.py
