# `every` and `start_step` take `session.log`'s step rule, and `every` keeps its earlier message

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

BUG-05: a bool is an `int`, so `start_step=True` was written as `"step": true`, which every reader refuses.

## Decision

`_plan_session` passes `every` (least 1) and `start_step` through `_explicit_step`, so a bool, a float or anything not an integer raises TypeError. Before that, an integral `every` below 1 raises `ValueError("every must be at least 1")`, the message it had before the rule.

## Consequences

sdk/tests/test_init_arguments.py:54 matches that message; `_explicit_step`'s docstring states the BUG-05 rule.

## Where

- sdk/src/tensorquill/capture_options.py
