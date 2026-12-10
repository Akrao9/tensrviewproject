# Verdict counts are kept per stream, told once on its acknowledgement, and the table of unacknowledged rows is bounded

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Each acknowledgement carries the seven verdict counts of the stream's batches taken since its last one. A row sent again before it is acknowledged must not be counted twice. The table of rows received and not acknowledged (`unacknowledged`) must stay within a bound even under many streams that are never acknowledged.

## Decision

Every row is counted except those sent again; a counted row is kept among the rows received and not acknowledged once its batch is taken whole, so a resend is recognised. On an acknowledgement, the stream's batches other than the one being taken are covered by the offset told and settled, and their counts are let go; a count of a batch that no stream owns any more (none should be) is let go too, so nothing is kept for ever. When the table would grow, it is made anew at twice its rows, clamped to at most the bound's size, because the standard map's growth would double past the table the bound fills once slots of rows let go of (by an acknowledgement, or by forgetting the oldest streams) have used up its room.

## Consequences

hashbrown's load factor is 7/8: a table of 8,192 slots holds 7,168 entries before it grows, which is the bound the unit test asserts after 1,000 streams of 100 rows each (100,000 rows) never acknowledged, and again after 1,000 cycles of 2,000 rows let go by acknowledgements.

## Where

- server/src/ingest/proving.rs
