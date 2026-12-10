# The beat file's hand-off between the training thread and the writer thread relies on three orderings

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The training thread only sets values and events; the beat file's own thread reads them and writes. No lock is taken.

## Decision

(1) `stop_capture` sets `capture_stopped_step` before `capture_stopped`, so a write that reads the reason reads the step that goes with it. (2) The writer clears `_changed`, `_urgent` and `_owed` before it writes, so a change made during the write wakes the next wait instead of being lost. (3) `_owed` starts True: the first write is owed from the start, so a close that comes before the loop has run still writes a beat.

## Consequences

Reordering any of these loses a beat or writes a stop reason without its step.

## Where

- sdk/src/tensorquill/beatfile.py
