# The activation compare's result has its own 1 MiB cap, far below the intake's 64 MiB

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The result of the cross-rank activation compare travels in the judge's report under the status's `replica.probe`, beside the replica comparison, and the server's intake refuses a body over 64 MiB (`BODY_CAP` in server/src/judge.rs).

## Decision

`SECTION_BYTES` (1 << 20, 1 MiB of JSON) is the result's own cap, used by `bounded`, set far below the intake's 64 MiB so the section cannot crowd out the rest of a report.

## Consequences

A result larger than 1 MiB is cut by `bounded` (full entries first, then all but the first incident's numbers), and when even its stub does not fit, `not_sent` keeps about 170 bytes.

## Where

- sdk/src/tensorquill/activation_compare.py
