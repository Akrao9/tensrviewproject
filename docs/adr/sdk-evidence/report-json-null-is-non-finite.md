# A null scalar in a server report reads as "not finite"

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The server's report is strict JSON: a NaN or an Inf is written as null there (`judge.wire_safe`).

## Decision

`_scalar_lines` formats a None value as "not finite".

## Consequences

A scalar context from a report names a non-finite value rather than showing "None".

## Where

- sdk/src/tensorquill/evidence_summary.py
