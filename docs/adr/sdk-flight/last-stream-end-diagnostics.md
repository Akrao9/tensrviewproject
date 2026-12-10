# The sender keeps text-only diagnostics of the last stream that ended without its own close (last_stream_end)

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lane AD4: the plan recorded unexplained endings, "h2 protocol error", in 3 of 22 synthetic runs. `last_error` is cleared by later progress, so it cannot explain an earlier ending. An error object's traceback holds the stream's frames, a reference cycle (`_without_traceback`).

## Decision

`last_stream_end` is set beside `last_error` when a stream fails before `done_writing`, and kept after later progress (which clears `last_error`); see `_note_stream_end`. It holds no token and no header. The ack reader's error is kept as text only (`_brief`), never as the error object.

## Consequences

A stream ending can be explained after the run without holding the stream's frames alive.

## Where

- sdk/src/tensorquill/flight_sender.py
