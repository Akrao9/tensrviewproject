# Which identity fields the sender checks before sending a line

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The sender checks a line's identity before it sends it (WAVE_AF_CONTRACT.md section 10). A version the server does not read must reach the server to be counted (RS10). Wave AO, BUG-02: a line of record version 2 without `"record": "scalars"`, or with a bad `seq`, was sent as a step row of record_version 2 with a null `seq`, which a server stored as a training step in a part every Python reader then refused.

## Decision

SENDER_FIELDS are rank, attempt and step, not schema_version, so a version the server does not read is sent for the server to count. A line of record version 2, which this package reads as the scalar-only record alone, is also checked on its schema_version (_SCALAR_FIELDS): identity.check then refuses one with no `"record": "scalars"`, and one whose `seq` is not an integer of 0 or more that Int64 holds.

## Consequences

Such a line is skipped and counted on the sender's side instead of poisoning the store.

## Where

- sdk/src/tensorquill/flight_rows.py
