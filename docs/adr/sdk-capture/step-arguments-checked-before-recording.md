# session.step() checks `skipped` and `step=` before anything of the step is recorded

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A tensor's truth and its repr are device syncs. A NumPy integer step stopped capture at the write (JSON cannot hold it); a bool, float, negative number or one past Int64 was written and every reader then refused the whole file.

## Decision

On closed or stopped sessions `step()` returns first with no raise, as for `lr`. Otherwise `skipped` must be a bool (not 1 or 0, not a tensor) and the TypeError names only the type. `step=` follows `log`'s rule (`_explicit_step`): a NumPy integer is taken as an int, and a bool, a float, a negative number or one past Int64 raises.

## Consequences

Bad arguments raise at the call instead of breaking the file.

## Where

- sdk/src/tensorquill/capture.py
