# How a batch's byte range, dropped rows and refusals are checked and worded

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A batch claims bytes [start, end) of its source file; the server confirms or refuses those bytes, and a refusal is answered with a range the sender acts on (flight.refusal_outcome in the SDK). From the review of Dec 6, 2026: once the `source_base` check was removed, nothing bounded a batch's start from below, and rows at bytes -10000 to -9763 were stored.

## Decision

A batch's bytes are offsets of its source file: never negative, and its end not below its start; its end may be any offset up to i64::MAX (a file's offset is a signed 64-bit off_t, and the server does no arithmetic on one). These checks run before a batch that claims no bytes is let through. An empty batch that names no start starts where the stream's last batch taken ended (`accepted`), since the end batch of a stream that sent rows claims no bytes; with no start to take it is refused. A message is read from the transport first and then decoded on its own (`Decoder`), so a malformed batch ends the stream with INVALID_ARGUMENT before anything of it is counted, placed or kept, and do_put cleans up as for any stream that ends in an error. A dropped row is filed under the batch's attempt (placed before anything of the batch was taken), never the attempt the row names, which is the sender's, unplaced, and may be anything. Where refused bytes begin: what the server told this stream, else the stream's own claim; only a stream that claims no start and was told nothing is named from what the rank was told. When the server holds the source past the batch's end through another stream (a sender with no offset file sending from byte 0), nothing of the batch is newly refused: the range is empty at the batch's end, which confirms nothing. A refusal's sentence is built from the server's words, the batch's schema (column and field names and types, chosen by the sender: schema, not values) and at most one step or `seq` number (a key of some row of the batch; every row of the batch gets the one sentence), never a cell's value.

## Consequences

No refusal of the row path formats a cell value; server/tests/ingest/proof/refused_rows.rs holds that. Negative byte offsets can no longer be stored.

## Where

- server/src/ingest/proving.rs
- server/src/ingest/rows.rs
- server/src/ingest/stream.rs
