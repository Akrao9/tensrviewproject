# The evidence lists thresholds only when one is off its default

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The six detector options are listed under the name a server's report lists them by.

## Decision

`thresholds` is written only when one of the six is not the default, so evidence at the defaults is what it was before the key.

## Consequences

Evidence at the defaults is what it was before the key.

## Where

- sdk/src/tensorquill/evidence_rank.py
