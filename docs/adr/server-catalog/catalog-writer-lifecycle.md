# The catalog writer thread holds the lock for its life, sweeps everything after an unclean stop, and is disabled after a clean stop

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The lock beside the catalog file keeps a second writer out. A dropped `Catalog` ends its thread as a crash would, without waiting for it (server/src/catalog.rs Drop). At a crash an event can be lost in the channel, and then it is on no list of stale runs; a finished run can still be written to. `Catalog::stop` is called after the server's last put and joins the writer thread.

## Decision

The lock is moved into the writer thread and dropped when the thread ends, not before. A start that builds or resyncs sweeps all runs (`Sweep::All`), finished ones too. Once `Catalog::stop` has joined the thread, `disabled` is set: offers made after the last put find no thread and are not counted as stale. (A `Stop` message that reaches the thread without `Catalog::stop`, as in tests.rs, leaves offers counted.)

## Consequences

No writer ever runs without the lock; a crash cannot leave the catalog permanently behind the store; offers after a clean stop do not show as stale.

## Where

- server/src/catalog.rs
- server/src/catalog/writer.rs
