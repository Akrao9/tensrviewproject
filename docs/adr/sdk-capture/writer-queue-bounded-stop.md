# The writer queue is bounded, and capture stops for the session when the sink falls a full queue behind; training never waits

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The writer thread hands records to the sink. A sink can fall behind, for example on a stalled network filesystem. TensorBoard's SummaryWriter bounds its queue the same way (`max_queue=10`). The bound was the author's decision on C03, and its size (QUEUE_STEPS, QUEUE_MIN_RINGS) the author's decision too.

## Decision

The queue (`_WriterQueue`, sized by `_queue_blocks(every)`) lets the writer fall about `QUEUE_STEPS` (400) steps behind at any `every`, and never fewer than `QUEUE_MIN_RINGS` (2) rings (`_queue_rings`). When it is full (`Session._put`), capture stops for the session (`_stop`) instead of holding every unwritten step in memory or making training wait. Training never waits for the sink.

## Consequences

Memory is bounded and training is never slowed by a slow disk; a sink that stalls long enough costs the rest of the session's records, with a warning.

## Where

- sdk/src/tensorquill/capture.py
