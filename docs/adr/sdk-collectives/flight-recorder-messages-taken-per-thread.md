# The Flight Recorder analyzer's messages are taken by a per-thread logger filter, never by swapping sys.stdout or sys.stderr

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

PyTorch's analyzer reports through a logger named "Flight Recorder" (`fr_logger.FlightRecorderLogger`) that prints to the console, and logs a note at import when `tabulate` is not installed, on that same logger. The logger must be named before the analyzer module is imported. `sys.stdout` and `sys.stderr` are the whole process's.

## Decision

`_LOGGER_NAME` = "Flight Recorder" is PyTorch's name for that logger, so the import itself runs inside `_messages_of_this_thread(logging.getLogger(_LOGGER_NAME), lower=False)`, and the analysis runs inside `_messages_of_this_thread(FlightRecorderLogger().logger)`. Streams are not swapped: two analyses at once could leave either one a dead buffer, and the analyzer's own console handler, made at that import, would write into the buffer for good.

## Consequences

Two analyses in two threads do not undo each other; a rename of PyTorch's logger would let the import note reach the console.

## Where

- sdk/src/tensorquill/collectives.py
