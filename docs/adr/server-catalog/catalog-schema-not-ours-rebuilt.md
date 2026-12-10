# A catalog file with no `catalog` table is read as not our schema, which a build remakes

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

SQLite reports a query against a missing table as `SqliteFailure` with `ErrorCode::Unknown`.

## Decision

Reading a key from the `catalog` table maps that error to no value, so the store ID and clean-stop facts read false and the start builds the schema again.

## Consequences

A file of ours without the table is rebuilt instead of failing the start.

## Where

- server/src/catalog/schema.rs
