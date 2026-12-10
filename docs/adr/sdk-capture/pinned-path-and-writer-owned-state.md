# With the pinned-memory flush, router reasons are judged on the writer and every block is settled there in queue order, for the whole session

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lane AQ-1 added the pinned-memory flush (`init(pinned_flush=True)`, see `_CudaCopies`). On that path the writer judges routers' index ranges (`_settle`).

## Decision

The mode is the session's, fixed at init: with it, every block is settled on the writer, in queue order, even after the copy itself has fallen back to a blocking read (`pinned_flush` turns False then, said once). On the pinned path the writer keeps each router's first reason (`_router_first`), while the hook's own list stays the training thread's; the said set is read and added to by the writer too, so it is guarded by `_said_lock`.

## Consequences

Block order is kept after a fallback; the said set is safe across the two threads.

## Where

- sdk/src/tensorquill/capture.py
