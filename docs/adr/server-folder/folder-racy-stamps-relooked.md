# A file or folder stamp too young to be trusted as unchanged is looked at again every poll

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A modification stamp read within its time's step of a change cannot prove the file or folder unchanged (git's racy rule).

## Decision

A folder stamp that is racy is listed again at the next poll, until it is old enough. A records file whose stamp is racy wakes its follower for a look at the file's identity at its offset, every poll until the stamp is old enough. In a pass, a file whose modified or changed stamp is racy is verified at its offset like a changed one.

## Consequences

A change made within the clock step of the last look is not missed.

## Where

- server/src/folder.rs
- server/src/folder/follow.rs
