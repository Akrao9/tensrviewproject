# The gzip records form: one member a write with a TQ length field, and one reading rule shared with the server

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lane GZ; the owner's decision of Nov 28, 2026. A reader must tell a member still being written from one a killed job left cut short, without waiting for more.

## Decision

A gzip records file is gzip members joined end to end, one member a `write` (each batch the writer thread flushes), each holding the same JSON lines as the plain form; an ordinary `.gz` that `zcat`, `gzip.open` and pandas read whole. Each member the sink writes has a fixed 20-byte header with one extra field (RFC 1952 section 2.3.1.1): magic `1f 8b 08 04` (ID1 ID2, CM deflate, FLG with FEXTRA alone), XLEN 8, subfield `TQ` of 4 bytes holding the member's whole length, little-endian, header and trailer included; a reader that knows nothing of it passes over it, as the RFC says. One reading rule in every reader here and in the server's folder reader (`server/src/folder/gz.rs`): a member starts at the file's start or where the one before ended; it is complete when its deflate data ends where its header's length says (or, with no TQ field, where its deflate data ends) and its trailer's CRC-32 and length match (and the header CRC-16 when present). Its text is at most `MEMBER_MOST_BYTES` (256 MiB, the converter's largest batch); a longer one is not complete and is read no further, so a hostile or broken file cannot make a reader inflate more (peak about twice a member's text). A complete member whose text lacks a final newline is read with one added. An incomplete member is cut when a complete member the sink wrote (found by its first 4 bytes and TQ field) starts after it; the bytes up to that member stand as one line, `CUT_LINE`, neither JSON nor blank, counted as a torn line by every reader (`read_jsonl`'s lines left out, the sender's `skipped_lines`, the server's `lines_skipped`) and never parsed. An incomplete member with nothing complete after it is still being written or the last thing a killed job wrote: a live reader waits at its start; a whole-file reader counts it as one cut line. The sink cuts a write's text into members of at most `MEMBER_WRITE_BYTES` (16 MiB) at line ends (a longer line is a member of its own), far below the reader's bound. The magic scan overlaps blocks by len(magic)-1 bytes so a magic across two blocks is found in the second.

## Consequences

A live reader's offset counts compressed bytes and is always at a member's start; the bytes before it never change in an append-only file, so the identity windows (flight's offset file, the server's offsets object) are taken over them unchanged. A new session appending after a killed job's cut member leaves exactly the cut case.

## Where

- sdk/src/tensorquill/sink.py
