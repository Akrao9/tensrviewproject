# An answer is taken only on the stream it belongs to

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A stream let go (keep-alives unanswered, a call parked) can still deliver answers on its ack reader later. Server rule L4: an offset is acknowledged only on the stream that sent it.

## Decision

Each stream has a number (`_stream_no`). A new stream bumps it and resets the sender's state under `_answers_lock`; the ack reader checks the number under the same lock before it takes an answer, so an answer read for an earlier stream changes nothing. An ack of an offset this stream did not send is not taken (L4).

## Consequences

A late answer of a parked call cannot move the offset or counts of the stream that replaced it.

## Where

- sdk/src/tensorquill/flight_sender.py
