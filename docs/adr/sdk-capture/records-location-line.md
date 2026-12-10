# The line saying where the records are is printed at close only when no exception ended the session

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Rank 0 prints where the records are, once (`init` prepares the line).

## Decision

close() prints the closing line only without an exception: a process that ends with one prints its traceback first, whose last line should stay the last line on standard error.

## Consequences

After an exception the location line is not printed at close.

## Where

- sdk/src/tensorquill/capture.py
