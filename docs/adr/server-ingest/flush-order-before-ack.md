# A flush stores parts, then scalar rows, then the ledgers, and only then acknowledges

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

An offset may be acknowledged only once every row before it is stored, of both kinds (scalar-only rows go in an object of their own, WAVE_AL_CONTRACT.md section 4.5), and once each attempt's ledger is written (contract point 8). Provenance: lane FR-4 round 3 for the idle release.

## Decision

After the parts, the scalar-only rows are flushed; an acknowledgement waits for the next flush that stores the scalar rows. Then each attempt's ledger is appended. Then each stream owed an offset is told it, with its own batches' counts, the stream that sent last told last. The rows received that the offset covers are counted acknowledged only when the answer was sent: a stream whose sender is gone has them sent again, and they are not counted again. The attempts touched are let go only once an acknowledgement named them: a flush that tells no stream anything (one that makes room in the middle of a batch) keeps them for the batch's own. An idle folder's rows let go of the buffer once nothing they sent waits, by a field cleared under the lock already held, so the acknowledgement path holds it no longer.

## Consequences

An acknowledgement always means stored and in the ledger.

## Where

- server/src/ingest/flush.rs
