# The heartbeat thread and the session thread share state in an order that keeps each beat consistent

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The session thread sets the phase and the capture stop (stop_capture) while the heartbeat thread is sending beats; no lock is taken. Provenance: detector rules contract, part 7 (capture_stopped_step).

## Decision

stop_capture sets capture_stopped_step before capture_stopped, so a beat that reads the reason reads the step that goes with it; the beat reads capture_stopped once, so the same value is sent and marked told, and reads the step after it. The run loop clears the _changed event before it sends a beat, so a phase change made while that beat is being sent wakes the next wait instead of being lost.

## Consequences

Reordering either write in stop_capture, re-reading capture_stopped in _beat, or clearing the event after the beat would send a reason without its step, mark a value told that was not sent, or delay a phase change by a whole interval.

## Where

- sdk/src/tensorquill/flight_heartbeat.py
