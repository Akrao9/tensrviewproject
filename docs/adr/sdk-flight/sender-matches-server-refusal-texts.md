# The sender recognises the server's refusals by their exact text, held equal to the server's by tests

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A Flight error reaches the sender as text only. The sender must tell a refusal for good (a run ID the server refuses) from a retryable one (a malformed batch, a metadata version the server does not read) and say which versions an older server reads.

## Decision

MALFORMED_BATCH is the server's message for a record batch its Arrow IPC reader cannot decode (`MALFORMED_BATCH` in server/src/ingest.rs), held equal to it by sdk/tests/test_sender_malformed_batch.py. RUN_ID_REFUSED is the start of the server's refusal of a stream's run ID (`parse_descriptor` in server/src/ingest.rs, sent as INVALID_ARGUMENT at the stream's first message): an ID holding a character other than letters, digits, '-', '_' and '.', or more than the server's limit of bytes; held equal by sdk/tests/test_sender_refused_run_id.py. _REFUSED_VERSION reads a server's refusal of a batch metadata version in either wording: a protocol 4 server's singular "this server reads version 1" or a protocol 5 server's plural "this server reads versions 1 and 2", both pinned in sdk/tests/fixtures/wave_al/refusal.json, which the server's own test reads too.

## Consequences

A change to the server's wording must change these texts with it; the tests fail otherwise.

## Where

- sdk/src/tensorquill/flight_errors.py
