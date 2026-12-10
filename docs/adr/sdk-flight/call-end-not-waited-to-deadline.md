# After done_writing the sender stops waiting once every batch is confirmed and every row accounted for

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

After `done_writing()` the server stores what it holds and sends the last ack. A server can hold the call open after its last answer.

## Decision

The sender waits until the server ends the call, or every batch is confirmed and every row of them accounted for (nothing held, no batch rows pending), or the deadline, so a server holding the call open is not waited on to the deadline. Not after the rank's end was sent (end-message-on-close).

## Consequences

A clean close returns as soon as its rows are proven.

## Where

- sdk/src/tensorquill/flight_sender.py
