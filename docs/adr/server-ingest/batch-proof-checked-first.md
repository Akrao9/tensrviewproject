# A version 3 batch's proof is checked before anything of it is taken, and its counts belong to its stream

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Upload proof (lane S2): a version 3 batch carries each row's hash and place and must tile its bytes.

## Decision

Columns, source and tiling are checked before anything of the batch is taken apart, placed or kept; a batch that does not tile its bytes is refused whole, and so is a batch naming a gzip member with another line count than the first batch that named it gave (decided Dec 5, 2026). A batch whose proof columns cannot be read has no place or hash, so only a refusal with a column is recorded and confirmed. The batch counts under its own number and its stream's until it is taken whole (`proving::Proofs`); another stream's counts stay that stream's. Its dropped rows are recorded under the attempt its sender names, else its rows', else the one the rank's rows are stored under; with none known, a batch with a row to record is refused rather than filed under a made-up one (decided Dec 5, 2026).

## Consequences

The ledger never records an unproven row or an invented attempt.

## Where

- server/src/ingest/accept.rs
