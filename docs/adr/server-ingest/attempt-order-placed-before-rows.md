# Every attempt of a batch is placed in the store's order before any row is taken, in the order the rows first name them

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Contract 1: each rank has an attempt order in `attempts.json`. Until wave AO (BUG-07) step rows' attempts were placed before scalar rows': a file whose first line was an earlier attempt's scalar-only record placed that attempt after the next one when the lines came in one batch, and a point the next attempt rolled back came back in its series.

## Decision

A batch that cannot have every attempt placed is refused and sent again. A scalar row's attempt is placed as a step row's is, and attempts are placed in the order they first appear in the rows as sent (`attempts_in_row_order`), so the order does not depend on how the sender cut its batches.

## Consequences

The order a restarted server reads is the one acknowledged.

## Where

- server/src/ingest/accept.rs
