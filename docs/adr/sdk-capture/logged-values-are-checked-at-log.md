# Logged values are checked and copied at log time so the writer never fails on them

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A tensor value could keep a larger tensor alive or change after logging. An integer of more than 4300 digits stopped capture: the writer's `json.dumps` raised ValueError past Python's limit (`sys.get_int_max_str_digits`), and every reader's `json.loads` has the same limit. A Fraction past float64's range raised OverflowError out of `float()` into the caller. Under trace, reading an integer specialized it, and a count that changed at every call recompiled the function each time.

## Decision

A tensor value is copied (float64, float32 on MPS). An integer is kept exactly, not as a float (a reader counts one past a float), up to 4300 digits; a longer one raises ValueError at `log`, never showing the value, since its text is what raises; it is not judged while traced, where an integer that long can only be a constant (a stated limit). A real too large for a float raises ValueError with the reason.

## Consequences

Errors land at the caller's `log`, not in the writer thread.

## Where

- sdk/src/tensorquill/capture.py
