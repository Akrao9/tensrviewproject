# When a parked folder follower is woken

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Many ranks can be woken by one change of the folder, and I/O permits are limited. A closed session's records file never changes again.

## Decision

A look owed and not started (no I/O permit free) counts as busy, so the follower comes back for it on the clock: parked, nothing else would bring it and an end marker would go unread. While ingest waits, the next try comes when its wait is over, whatever the listing says, waking at most every poll so the beat and the end are handed on; once it is over and a pass found nothing to put, the follower parks, never in a loop. When the listing saw the records file or a file beside it change, the next pass looks beside the file whatever its poll says (`looked_at = None`). Bug prevented: without it, a change that came within the poll of the last look (an end marker written soon after the last rows were read) found no look due, the follower parked again on its old look, and it stayed so.

## Consequences

An end marker is never left unread.

## Where

- server/src/folder/follow.rs
