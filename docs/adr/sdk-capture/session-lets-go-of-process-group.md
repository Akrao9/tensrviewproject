# A stopped or closed session keeps no reference that holds the process group alive

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A kept exception traceback holds the writer's frame and through it the session, which then outlives its last reference until a garbage collection and keeps its `replica_group` alive after `destroy_process_group`.

## Decision

The writer keeps a sink error without its traceback (`_without_traceback`), and `_stop` sets `writer_error` without frames, so there is no reference cycle through the session (`_drain`). A closed session issues no collective again (its optimizer hooks are off), so `close()` lets go of the process group (`_replica_group = None`): one the job destroys is not kept alive by a session object the caller still holds. It lets go of the store too, once the writer can no longer read the launch (`_drop_launch_source`).

## Consequences

The caller can hold a session object after close without keeping the process group or store alive.

## Where

- sdk/src/tensorquill/capture.py
