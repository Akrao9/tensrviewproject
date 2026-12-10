# For a .jsonl.gz file offsets count compressed file bytes and batches are whole members

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A gzip file's offsets count its compressed bytes, and a batch is whole members (`read_batch`).

## Decision

The batch caps are measured on the lines' bytes, not the file's, so a batch may pass the step and byte caps by one member. A skipped line in a gzip file is located as a line number of the members from a byte offset, since the offset counts the file's own bytes (a member's), not a line's.

## Consequences

Batch sizes are approximate for gzip files.

## Where

- sdk/src/tensorquill/flight_sender.py
