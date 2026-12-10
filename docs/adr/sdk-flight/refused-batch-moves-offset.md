# A batch the server refused for good, naming the exact range sent, is passed over and counts as progress

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

RS10 (detector rules contract, part 8): the server can refuse a batch for good and name the exact byte range this sender sent.

## Decision

Such a batch's bytes are passed over: it is counted in `refused_batches`, `last_refused` keeps the last such range with its column, and the saved offset moves to the refused range's end. Because the offset moved, `_refusal` sets `_progress`, so the next stream goes at once (the backoff starts again from its base) and not after a growing backoff.

## Consequences

Those steps are not stored and not sent again; the local file keeps them, and close() returns False (close-false-while-file-not-whole).

## Where

- sdk/src/tensorquill/flight_sender.py
