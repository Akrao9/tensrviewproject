# How the scalars lock is taken: sections keep their take in a local `locked` that starts at None, the freeze lock is re-entrant, and waits are bounded

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Writes to the scalar rows come from the training thread, other threads (a log under "eval", a flush that swaps the list out, AUDIT A-6) and signal handlers that close, flush or log. `_section_holds` finds whether this thread is inside a locked section by reading frames' `locked` locals.

## Decision

Every section that takes the scalars lock assigns `locked = None` before the take and stores the take's result in it; `_section_holds` reads None as a section still taking (it may hold the lock already) and True as holding. The append of a scalar-only record is under the lock because a flush on another thread swaps the list out. The freeze lock is an RLock because a signal handler that closes, flushes or logs under "eval" may run on a thread that already holds it inside `_freeze_scalars` or `_thaw_scalars`. `_take_for_newest`'s wait loop ends because a hand-over still running past its bound is forgotten in `_wait_thawed`.

## Consequences

A section starting `locked` at False would let a handler that logged between take and store give the section's lock back (see the `_section_holds` docstring).

## Where

- sdk/src/tensorquill/capture.py
