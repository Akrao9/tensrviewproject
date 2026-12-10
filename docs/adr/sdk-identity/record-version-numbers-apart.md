# A record's schema_version is kept apart from the batch metadata and stored row versions

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

WAVE_AL_CONTRACT.md section 3 keeps four version numbers apart.

## Decision

`identity.SCHEMA_VERSIONS` (0, 1, 2) are the record versions this package reads, a record's own `schema_version` as in the `.jsonl` file. They are neither the batch metadata's version (`flight.SCHEMA_VERSION`) nor a stored row's (`flight.ROW_VERSION`), and the record's own version travels in the row's `record_version`.

## Consequences

Raising one version number does not change the others.

## Where

- sdk/src/tensorquill/identity.py
