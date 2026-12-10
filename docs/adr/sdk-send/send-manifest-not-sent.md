# The send command never sends the run's manifest

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The server writes run.json from any manifest a stream carries and replaces one that differs, and offers no way over its Flight endpoint to see the one it holds.

## Decision

A send made after the run sends no manifest, so it cannot replace the one the server holds; the line for rank 0 notes it.

## Consequences

A run whose manifest never reached the server has none there after a send.

## Where

- sdk/src/tensorquill/send.py
