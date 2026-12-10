# A step record is schema_version 1 and a scalar-only record is version 2; a record without the key is version 0

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Step records and scalar-only records (written by `Session.log(..., step=N)`) go into the same records file. The scalar-only record was set out in `WAVE_AL_CONTRACT.md` section 4.2, answer Q1 a.

## Decision

`SCHEMA_VERSION` (1) is the version of the step-record format, and readers treat a record without `schema_version` as version 0. `SCALARS_SCHEMA_VERSION` (2) is the version of the scalar-only record only: only what changed takes version 2, so a step record stays version 1.

## Consequences

A reader tells a scalar-only record from a step record by its version; step records written before the scalar-only record existed still read the same.

## Where

- sdk/src/tensorquill/capture.py
