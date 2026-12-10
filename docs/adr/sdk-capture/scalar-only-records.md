# A scalar-only record left with no value is not written, and its seq is not reused

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Scalar-only records (`log(..., step=N)`) carry a `seq`. A value that fails as it is moved to the CPU is left out (`_put`).

## Decision

A scalar-only record left with no value is not written, as `log` writes none for no values; its `seq` is not reused, and a reader needs no seq to follow another.

## Consequences

Readers must accept gaps in `seq`.

## Where

- sdk/src/tensorquill/capture.py
