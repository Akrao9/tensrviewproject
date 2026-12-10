# How the folder follower reacts to ingest refusing or not taking rows

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The follower puts batches into ingest's rows; ingest can refuse a batch with a typed refusal, fail for another reason (not taking rows now), or fail to open rows for the rank. An acknowledgement covers every row held for the rank.

## Decision

Rows that cannot be opened are refused for the run or the rank, never for a line: the rank waits. A typed refusal is of this batch's rows alone: ingest keeps what these rows took before it and acknowledges it on the next rows' first part, so only the rows are made again and nothing is read again. Any other error means ingest does not take rows now: what was sent and not stored is sent again from the offset stored, once the wait is over. While the wait is on, nothing is tried, but the end, the beat and the liveness are still handed on from the looks beside the file.

## Consequences

No line is skipped because of a transient ingest failure, and a refusal does not cost a reread.

## Where

- server/src/folder/follow.rs
