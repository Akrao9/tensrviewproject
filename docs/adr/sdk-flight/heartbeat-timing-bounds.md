# The heartbeat's first beat waits briefly for the attempt, and its last beat is bounded under close()'s join

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Heartbeat.close() joins the heartbeat thread for 2 s. A new process should name its attempt before its stream opens, so the server knows a job started again before the new attempt stores any step. Training must never wait for the heartbeat.

## Decision

LAST_BEAT_SECONDS (1.5 s) bounds the last beat close() sends when a stop has not been told, kept under the join's 2 s so the join does not end before the beat. FIRST_BEAT_HOLD_SECONDS (2.0 s) is the most a new process's first heartbeat waits for the session to name its attempt; the stream's first connection waits for that beat. Both waits are on background threads only. In attach the heartbeat is made before the sender, since the stream's first connection waits for the heartbeat's first beat.

## Consequences

Raising LAST_BEAT_SECONDS to 2 s or more would let close() return while the last beat is still in flight. The first-beat hold is also stated in the Heartbeat class docstring.

## Where

- sdk/src/tensorquill/flight.py
- sdk/src/tensorquill/flight_heartbeat.py
