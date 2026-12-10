# A flush lets go of buffered rows and their quota charge only after every step that can fail

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A flush writes the buffered rows, reads the created object's proofs, and appends the ledger before acknowledging. If it let go of the buffer before a fallible read, a failure would lose the rows.

## Decision

The buffer and the quota charge of rows held with it are let go only after the reads above have succeeded, at the point where nothing below can fail. When `append_ledgers` runs, both row buffers have been written, so the timed-flush mark is cleared; only a transient ledger error needs another timed flush.

## Consequences

A store failure mid-flush leaves everything in place to be tried again.

## Where

- server/src/ingest/proving.rs
