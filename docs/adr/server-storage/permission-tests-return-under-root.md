# Permission tests return early when run as root

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Root lists any folder, so an unlistable folder cannot be made.

## Decision

The two staging tests that need an unlistable folder return early when the folder was listed anyway.

## Consequences

Under root they pass without checking anything.

## Where

- server/src/storage/staging_tests.rs
