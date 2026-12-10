# The writing loop reads the closing flag before it reads the file

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

close() can be signalled while the loop reads the file.

## Decision

Each pass reads `_closing` first, then the file, so nothing written before the close is missed: a pass that saw closing has read every line written before it.

## Consequences

A close never ends the stream with lines left unread.

## Where

- sdk/src/tensorquill/flight_sender.py
