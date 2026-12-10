# The folder route's stored offset moves only on an acknowledgement after the bytes' rows are stored

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The offset is written only after the server has acknowledged every row of those bytes (folder/offset.rs module doc).

## Decision

If the offset cannot be written, it stays where it was stored last and this is said: a restart reads more again, nothing is lost. For gzip members, the last put claims the members' end on these rows at the highest position yet, so only an acknowledgement after it is stored takes this entry, and the flush is that. At close, rows close stores what is held, so every batch sent is acknowledged once it returns, and the position it gives is taken as an ack.

## Consequences

A crash or write failure can only cause rereading, never loss.

## Where

- server/src/folder/follow.rs
