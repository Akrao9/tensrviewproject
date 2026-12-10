# Every acknowledged row must be accounted for by the server's verdict counts, compared at close

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The coordinator's decision of Dec 5, 2026: the upload proof's acknowledgement carries verdict counts. Counts for replays of rows in the server's buffer come with a later answer than the ack of their offset, and counts can arrive with an offset this sender cannot take yet.

## Decision

Both from byte 0 and kept in the offset file (`rows`, `accounted`): the rows in batches whose offset the server acknowledged, and the sum of the counts received for them. They are compared at close, after the last answer. Counts that came with an offset this sender could not take yet are held by that offset (`_held`) and counted once it is acknowledged; a new stream drops them, so a resend is never counted twice. A refused batch's rows are not acknowledged, so they are dropped from the rows to account. When an ack moves the offset, its counts are written with that offset in one write, so `_ack` returns without counting them again.

## Consequences

close() returns False while the two differ, and says which way.

## Where

- sdk/src/tensorquill/flight_sender.py
