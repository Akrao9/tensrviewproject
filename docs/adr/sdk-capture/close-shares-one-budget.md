# Everything close() waits for shares one deadline; training never waits for the writer

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`close()` must never wait without bound (`CLOSE_SECONDS`). The `atexit` close passes a smaller budget (`_seconds`).

## Decision

During training `_enqueue` offers a block with no wait; in `close()` no training step waits, so a writer that is slow but working gets until the close's deadline (`_close_by`) to make room for the last block. Everything close() waits for shares this one budget: the writer, the beat file's last beat and the stop notice; `_seconds` gives less, from the `atexit` close's own budget. The beat file is closed inside the budget's rest: on a hung disk the writer has spent it, and the last beat is not waited for.

## Consequences

On a hung disk the last beat may be lost rather than close() overrunning its bound.

## Where

- sdk/src/tensorquill/capture.py
