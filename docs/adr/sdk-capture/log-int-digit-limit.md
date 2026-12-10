# log takes integers of at most 4300 decimal digits, a fixed limit

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Python's `json` writes or reads integers of at most 4300 digits by default (`sys.int_info`'s `default_max_str_digits`).

## Decision

The limit is fixed in the module, not read from `sys`: a reader in another process has the default. An integer of 14,284 bits or fewer has at most 4300 digits (2**14284 is about 10**4299.98), so only a longer one is compared with 10**4300 (`_MOST_INT_BITS`, `_TOO_MANY_DIGITS`).

## Consequences

Raising the interpreter's limit does not let a longer integer into a record.

## Where

- sdk/src/tensorquill/capture.py
