# A sink error's stop names the last step whose write returned, and the first stop is kept

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

When the sink fails, StreamingSink.close() tells the heartbeat and sets the end the stream sends (section 9) to `capture_stopped` with the step (detector rules contract, part 7; wave AO, BUG-24 d).

## Decision

write() counts a record's step only once the sink's write returned, so a record whose write raised is not counted. close() sets the stream's end only unless the session set a capture_stopped end already: the first stop is the one kept, as the heartbeat keeps it.

## Consequences

The stream's end and the heartbeat name the same stop and the same step.

## Where

- sdk/src/tensorquill/flight.py
