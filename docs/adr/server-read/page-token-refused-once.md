# A bad page token is refused only in rows_prepared

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The page token is read in two places.

## Decision

When sizing parts, a page after a token starts past the token's row as rows_prepared reads it; a token it refuses is ignored here because rows_prepared refuses it.

## Consequences

One refusal path for a bad token.

## Where

- server/src/read/rows.rs
