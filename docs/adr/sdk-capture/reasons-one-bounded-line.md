# A refusal reason from an exception is one bounded line with no "; "

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The reason is written into a record and printed in the evidence, which joins several routers' reasons with "; ".

## Decision

`_short` collapses whitespace, replaces "; " with ", " and cuts to 200 characters.

## Consequences

Also stated in `_refusal`'s docstring.

## Where

- sdk/src/tensorquill/capture_stats.py
