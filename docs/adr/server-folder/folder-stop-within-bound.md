# At stop, a follower that does not return within the bound is aborted with its offset where it was stored

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The folder route stops every follower at its next wait when the server stops, waiting up to `STOP_WITHIN`.

## Decision

A follower held in a call that does not return within the bound is left: its task is aborted, what it had not sent is not sent, and its offset stays where it was stored.

## Consequences

The server's stop is bounded; the next start resends from the stored offset.

## Where

- server/src/folder.rs
