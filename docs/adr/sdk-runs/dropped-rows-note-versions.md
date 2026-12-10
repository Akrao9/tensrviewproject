# The dropped-rows note names unsupported schema versions only for a run that has such rows

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Since wave AA the server also drops a row whose `schema_version` it does not support (RS10), counted under the key `unsupported_schema_version` (`server/src/ingest.rs`, `UNSUPPORTED_SCHEMA_VERSION`).

## Decision

`dropped_rows` uses `DROPPED_ROWS_NOTE_WITH_VERSIONS` only when `unsupported_schema_version` is among the keys counted, and `DROPPED_ROWS_NOTE` otherwise.

## Consequences

A run that dropped rows for null keys alone reads as it did before wave AA.

## Where

- sdk/src/tensorquill/runs_not_stored.py
