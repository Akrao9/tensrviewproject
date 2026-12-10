# A write to the newest ring row finds the ring gone when a signal handler's close() or flush() took it, and the value is said left out

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A signal handler that calls `close()` or `flush()` can run between reading the ring and writing its last row (AUDIT B-19, held by sdk/tests/test_capture_interrupted_step.py:1241).

## Decision

Writes to `_ring_scalars[-1]` and `_ring_checkpoint[-1]` catch IndexError and say the value (scalars, pending scalars at close, a checkpoint load) left out with no step to carry it. A hand-over that a handler's close() interrupted ends the queue, and `_commit` returns instead of stopping capture.

## Consequences

No exception into training from a handler's close or flush mid-write.

## Where

- sdk/src/tensorquill/capture.py
