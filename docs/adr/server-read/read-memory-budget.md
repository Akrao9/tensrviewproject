# How a read sizes and bounds the memory it holds

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Reads reserve their memory from a budget before running. The page's estimate was measured against a counting allocator (read_api_page_memory).

## Decision

A page of rows: every row of a part is looked at, in whatever order the part holds them (a part another tool wrote need not be in step order), and what is held stays within a page and a quarter. The parts a page reads are walked in order until its rows and bytes are filled, each sized from its own footer (`part_shape`), FOOTERS_AT_ONCE read ahead, so every part read is sized wherever its wide part sits; the writer takes rows while the page has room (its first row whatever its size), then one row past them, which tells it a token is owed. Steps in a part are counted in i128, since a part from step 0 to i64::MAX holds more steps than i64 counts. Cost: while scanning, the rows kept (a page and a quarter), the row group fetched and a decoded batch with its pages decompressed beside it; while writing, the rows and the body they are copied into. The body is written in pieces, each row's text (written by serde_json in `scan`) freed once written, so rows and body together hold about a page; the page's own keys are fixed text and its values written by serde_json. Series: a small scalars object is read whole and its points held, about eight times its size; a larger one by row groups, the largest held at once. A small part is fetched whole and decoded on a thread of its own, several at once (the cost of a store of many small parts is theirs); a larger one is counted from its footer.

## Consequences

A read's memory stays within what it reserved.

## Where

- server/src/read/rows.rs
- server/src/read/series.rs
