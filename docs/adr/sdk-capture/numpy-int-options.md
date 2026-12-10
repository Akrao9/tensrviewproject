# every and start_step are turned into int after the checks, so a NumPy integer is written as a plain int

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

BUG-05. `_plan_session` accepts an integer that is not an `int`, such as NumPy's.

## Decision

After the checks, `every` and `start_step` are converted with `int()`.

## Consequences

Records and JSON hold plain integers whatever integer type the caller passed.

## Where

- sdk/src/tensorquill/capture.py
