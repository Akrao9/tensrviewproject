# What each of the server's seven verdicts means, and which five make close() False

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A server of the upload proof (protocol 8) says of each record its acknowledgement covers a verdict, as counts by kind.

## Decision

VERDICTS are stored, replayed, conflict, gap, late, unproven and dropped; NOT_PROVEN (conflict, gap, late, unproven, dropped) are neither stored nor proven the same as stored, and any of them makes close() False. On the Flight route "replayed" means the server found, for a key it holds, the same hash and place and the same row, value by value (floats by their bits, JSON text as text; since Dec 5, 2026): the row sent equals the row stored. The hash and place remain the sender's word (the server has no line of its own to hash there), so a row sent with the stored hash and place and another value is a conflict, and one it cannot compare (a value in a column only one side has, or a stored part it cannot read) is unproven. "dropped" is a row the server could not store (a null key, say). A server of the proof sends all seven counts on each acknowledgement, for the batches its offset covers (rows that replay rows still in its buffer are counted on the ack after that buffer is stored), with "ledger" (an entry's number, or null when the batch needed none) and "ledgers" ({attempt: number}) when more than one attempt was touched.

## Consequences

Also set out in sdk/README.md, "What the server proves about an upload".

## Where

- sdk/src/tensorquill/flight_proof.py
