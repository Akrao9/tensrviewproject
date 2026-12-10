# What a refusal names and when its findings are written

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A refused batch must name the bytes it covers so the sender can confirm it (`confirm_refusal`, round 5).

## Decision

The first data batch's claimed start (`start_byte_offset`) is recorded on the stream, so a refusal on a stream that has been told nothing names where its bytes began. A refusal naming no column (a negative step, `seq` or attempt) is not confirmed, but its rows' findings are written now, by a flush, as `confirm_refusal`'s flush writes them; a flush that fails is said by the next one, and the refusal stands. Until Dec 7, 2026 they waited for the attempt's next ledger entry and, with none, were lost at a restart.

## Consequences

Refusal findings survive a restart.

## Where

- server/src/ingest/accept.rs
