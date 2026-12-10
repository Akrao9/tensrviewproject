# Rows not newer or dropped are counted once, on arrival, however often they are resent before an acknowledgement

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

L30. A sender resends from its last acknowledged offset after a flush failure or a stream end. Until Dec 2, 2026 resent batches counted every row they had kept as not newer; until Dec 7, 2026 rows at or below the highest place a source told and had not acknowledged were subtracted per source whatever their kind, so resent rows of one kind hid new rows of another, rows filling a gap or a rewritten file's rows were taken for resends, and two files of a rank sent in turn were each counted afresh.

## Decision

A row not newer, or dropped, that the server received and has not acknowledged is not counted again: the proof finds it identical to the row kept or counted at its place (`Ingest::judge`, `Ingest::record_dropped`, `proving::Proofs` unacknowledged). A row sent again after its acknowledgement is counted again. Counting happens once the rest of the batch is taken, since a batch refused before is sent again. The rows not kept are judged after the kept ones are held, so a row sent twice in one batch is found among them. Which rows arrived late is counted apart, when their part is stored; with no row kept, a step is confirmed late only behind a row of the open part.

## Consequences

The not-newer and dropped counts reflect distinct rows.

## Where

- server/src/ingest/accept.rs
