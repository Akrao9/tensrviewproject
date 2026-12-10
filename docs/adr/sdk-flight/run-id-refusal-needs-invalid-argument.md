# A run ID refusal stops the sender only when the server sent it as INVALID_ARGUMENT

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The server sends `RUN_ID_REFUSED` with status INVALID_ARGUMENT. The same words can appear quoted under another status.

## Decision

The refusal for good is read only from the text together with INVALID_ARGUMENT; the same words under UNAVAILABLE or INTERNAL are no refusal for good and are retried.

## Consequences

Held by test_sender_refused_run_id.py ("under UNAVAILABLE or INTERNAL it retries as for any outage").

## Where

- sdk/src/tensorquill/flight_sender.py
