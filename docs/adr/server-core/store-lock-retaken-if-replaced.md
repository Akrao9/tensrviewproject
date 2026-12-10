# A store lock file replaced between its open and its lock is locked once more

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The lock is held on the file at the path; `StoreLock::check` notices when that file was removed or replaced.

## Decision

In `take_with`, when the file locked is already gone or replaced at the first look, the lock is taken once more on the file there now; if that one is also gone or replaced, the start fails with the lost-lock line.

## Consequences

A race with another process replacing `ingest.lock` does not leave the server holding a lock on a file no longer at the path.

## Where

- server/src/store_lock.rs
