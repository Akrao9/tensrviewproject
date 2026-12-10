# A newer attempt owns the rank from its first batch, and the order is restored from attempts.json

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

An attempt is one init. Until Dec 3, 2026 the first batch's claim was only placed: attempts.json named the newer attempt while the status went on showing the earlier one and its last_step until a row of the newer attempt came, or the server started again.

## Decision

The first batch names the attempt whose process sends the stream (`sender_attempt`): the claim is placed in the rank's order and then told to the watchdog as a heartbeat's attempt is (`attempt_seen`), so a newer attempt owns the rank from its stream's first batch, whether that batch is a store query or rows of an earlier attempt, as the stored order says and a restart reads. At start, each rank taken up reads its order from the store's attempts.json, one small read per rank (contract 1), so a claim kept after the status was last written owns the rank; a rank with no such file (a store written before it) or whose file cannot be read reads its order at its first heartbeat or batch.

## Consequences

The status follows the newest attempt at once.

## Where

- server/src/ingest/statuses.rs
- server/src/ingest/stream.rs
