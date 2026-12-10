# An exception raised into close() before the writer is told to end undoes the close and leaves it owed

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A second Ctrl-C, or a signal whose handler raises while a handler's close() runs, can cut close() at any line.

## Decision

From the start of close() to the writer being told to end, an exception raised into the thread undoes the close: the session stays closed to every other call (no step, `log`, `data` or `flush()` is taken) and owes its end (`_close_owed`), so a later close(), the job's or the atexit one, runs it again: it flushes what is left (a cut hand-over is set back, `_hand_over`; a value pending stays pending, `_attach_pending`; a warning held for a value left out is given by it, `_close_said`, or held by it when the cut came before it was held, `_no_step_for`) and closes. The session is marked closed inside the undo, so no line between that mark and the undo can be cut without it. What an undone close had to say is kept for the one that runs again. The remaining budget (`room`) is computed inside the undo, since its calls are points where a cut can come.

## Consequences

Limits, each needing a further signal at an exact point: one at the `_open_sessions.add` of the undo (`WeakSet.add` is Python code) leaves the session owed but unknown to the exit close, so nothing more is written unless the job calls close() again; one on entering the undo's except clause (Python 3.10 runs a pending handler at a handler block's first instruction, by its ceval) leaves it closed and owing nothing, and the steps not yet flushed are lost. Not undone: a cut in the call that tells the writer to end (`offer`) or after it, while close() waits for the writer up to its bound, where a second Ctrl-C most likely lands: the steps already handed over are written as far as the writer gets before the process exits (a writer left asleep by a cut between a put and its notify looks again within `WRITER_WAKE_SECONDS`, so a process that exits sooner loses them), and the file reads as not closed.

## Where

- sdk/src/tensorquill/capture.py
