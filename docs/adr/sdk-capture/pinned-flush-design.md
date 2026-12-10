# The pinned-memory flush: one staging tensor, one async copy on a copy stream, two kept host buffers

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`init(pinned_flush=True)`, lane AQ-1. The training thread must not wait for the host copy, and the ring is overwritten by the next step on the training stream.

## Decision

A flush issues device work only, on the training thread: every tensor the block needs is packed into one fresh uint8 staging tensor on the current stream, each part at a 16-byte offset (`_PINNED_ALIGN`) so it can be viewed as any dtype. One copy into a pinned host buffer is issued on the session's own copy stream, which waits for an event recorded after the pack on the current stream (`cudaStreamWaitEvent`, not blocking the host); same dtype and both contiguous, so one `cudaMemcpyAsync`, which does not block for pinned memory. The staging tensor is `record_stream`-ed on the copy stream, so it is not reused before the copy is done even if dropped unread. The copy's event is made with `blocking=True` so the writer's wait yields the CPU instead of spinning. The writer waits for that event, takes the values out, gives the buffer back, and only then does what needs host values (`Session._settle`). `PINNED_BUFFERS` = 2 host buffers are kept (one read by the writer while the next is filled); while the writer holds both, a flush takes one more from PyTorch's caching host allocator, dropped after use, so what is pinned at once is bounded by the writer queue's bound. Any failure turns the path off for the session, said once, and the blocking `.cpu()` is used from then on.

## Consequences

The copy never reads the ring. sdk/README.md:141 states the switch is off by default and what was measured.

## Where

- sdk/src/tensorquill/capture_transfer.py
