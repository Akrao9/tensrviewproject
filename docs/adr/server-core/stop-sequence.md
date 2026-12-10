# How the server stops: open streams are not waited for, and the order of the last steps

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Open streams never end on their own.

## Decision

On a signal the server stops taking batches, lets a flush in progress finish, writes and judges what is buffered, writes each status to say the server stopped (not a stale verdict), and exits. The read API stops taking connections at once; reads in progress have their grace beside the ingest's stop, not before it, so a slow reader does not delay the last flush (a read writes nothing, so dropping one loses nothing). Then the folder reader, which returns within its bound whatever hangs, so no batch of it comes after ingest's stop; then ingest with its last flush; then the catalog, after the last put, so its clean stop is not ahead of the store.

## Consequences

The catalog never records a clean stop ahead of the store.

## Where

- server/src/main.rs
