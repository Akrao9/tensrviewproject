# Non-finite numbers inside tuples are converted as in lists

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

JSON has no NaN or infinity; `_finite` writes them as strings.

## Decision

A tuple is walked and written as a list, as `json.dumps` writes it.

## Consequences

History: a NaN inside a tuple used to raise.

## Where

- sdk/src/tensorquill/sink.py
