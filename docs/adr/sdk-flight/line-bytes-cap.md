# The sender never reads a plain line longer than 64 MiB, the server's largest message

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A batch of one line must still fit the server's largest Flight message, `MAX_MESSAGE_BYTES` in server/src/server.rs (64 MiB).

## Decision

LINE_BYTES_CAP (64 MiB) is the longest line of a plain records file the sender reads. A longer one could not fit the server's largest message, so the sender waits at it as at a line with no newline yet, never reading it whole.

## Consequences

A line past the cap stops the stream at it; send.py names such a line in its report.

## Where

- sdk/src/tensorquill/flight_file.py
