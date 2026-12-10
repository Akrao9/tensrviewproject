# While closing, the retry loop stops at once on a file that cannot be read

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

close() says the file cannot be read.

## Decision

When the sender is closing and the last error is `LocalFileUnreadable`, the run loop returns instead of retrying to the deadline: waiting would not change that.

## Consequences

A close on an unreadable file returns without waiting out its timeout.

## Where

- sdk/src/tensorquill/flight_sender.py
