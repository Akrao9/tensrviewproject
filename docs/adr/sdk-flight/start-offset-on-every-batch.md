# Every batch states where its bytes begin, and an empty batch names its end

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A refusal must name the exact range a batch covered (RS10, wave AE). A server of the upload proof refuses an empty version-3 batch that names no `start_byte_offset` as its stream's first (server/src/ingest/proving.rs).

## Decision

Since the upload proof's second round (Dec 5, 2026) every batch carries `start_byte_offset`: a batch of rows its start (the same number `_starts` holds), an empty one claiming no bytes its end.

## Consequences

History, not current behaviour: the comment also said that a server older than this ignores the key; no such server accepts this sender's metadata version 3 any longer.

## Where

- sdk/src/tensorquill/flight_sender.py
