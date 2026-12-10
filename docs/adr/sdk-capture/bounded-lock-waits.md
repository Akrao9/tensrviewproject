# Waits on the writer queue's lock, the scalars lock and a ring hand-over are bounded; past the bound the wait is given up

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The writer holds the queue's lock for a few microseconds. Every holder of a session's scalars lock keeps it for a few dictionary operations. A hand-over of the ring to the writer takes a device copy of the ring (milliseconds). A holder can fail to give a lock back: a process stopped and resumed, a long pause of its thread, a thread that died in a hand-over, a device that hangs.

## Decision

The training thread first yields the interpreter (`time.sleep(0)`, up to 100 times) while the writer holds the queue lock, then waits at most `QUEUE_LOCK_SECONDS` (1 s) before it takes the lock as lost (`_WriterQueue`). Any thread waits at most `SCALARS_LOCK_SECONDS` (1 s) for the scalars lock (`Session._take`); past that it is not waited for further, that one write is made without the lock, and this is said once per session. A write to the newest step's row from another thread waits at most `SCALARS_FLUSH_SECONDS` (10 s) for a hand-over to end (`Session._wait_thawed`); one that has not ended by then is forgotten.

## Consequences

No thread can hang on a lock whose holder is gone; the price is one write without the lock, or one wait of 10 s for a stuck hand-over.

## Where

- sdk/src/tensorquill/capture.py
