# A --catalog path is judged as given, and anything foreign at it is refused before anything is made beside it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The catalog file can be named by the --catalog flag or placed by default from the store ID. Rust `Path` methods normalise a trailing slash away, and a lock file `<path>.lock` is made beside the catalog. Provenance: lane AN-2, round 6.

## Decision

The flag text is judged as raw bytes before any `Path` method reads it: an empty name and a name ending with a slash (a folder) are refused. `place::resolve` is given an empty store ID for the flag case, since the store ID only names the default place and a flag path does not use it. Something at the path that is not a catalog of ours is refused (flag) or passed over (default) before anything is made beside it. If something not a catalog takes the path between that look and the open (`OpenError::NotOurs`), the lock this start made is removed unless it was there before.

## Consequences

No `<path>.lock` is ever left beside a folder or another program's file, even under a race between the check and the open.

## Where

- server/src/catalog.rs
