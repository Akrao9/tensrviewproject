# Status and report documents are streamed as stored, with a length known in advance and a cost of a few pieces

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Documents are read as streams of small pieces (`read::DocumentStream`, read.rs). The budget formula holds a listing's working memory as `max_reads × D`.

## Decision

The status and a report are written as they are stored, compact, as they are read: their cost is a few pieces (`STREAM_COST`) whatever their size, on either path (the catalog's copy of a report is the same document rewritten). The Content-Length of a streamed answer is the compact text's length, counted by the first read of the same version. A 304 has no body and sends no Content-Length, since a length there would name the file's (RFC 9110, section 8.6). A run listing reads each run's documents as streams of small digests, a few at once: its working memory is their buffers under its permit, so it reserves nothing; a body past `SMALL_BODY` overdraws the budget once written.

## Consequences

Large documents cost no more budget than small ones.

## Where

- server/src/http/answer.rs
- server/src/http/routes.rs
