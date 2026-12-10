# The writer sleeps at most one second on an empty queue before it looks again

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`offer` puts an item, then notifies the writer. An exception raised into the training thread between the two (a signal handler's, in a `close()` cut short and made again) left an item queued and the writer asleep; with no timeout it slept for good, the steps were never written and the file read as not closed.

## Decision

The writer's wait on an empty queue is bounded by `WRITER_WAKE_SECONDS` (1 s): it finds such an item at its next look. Nothing on the training thread waits for it.

## Consequences

A process that exits within that second still loses what was queued, and the file reads as not closed. The idle cost is one wake-up a second, a timed wait that returns and re-checks the queue's length: about 80 to 90 microseconds of the writer thread's CPU time a wake-up, measured on an Apple-silicon Mac on Nov 30, 2026.

## Where

- sdk/src/tensorquill/capture.py
