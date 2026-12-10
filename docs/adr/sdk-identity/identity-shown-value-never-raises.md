# A refused value is shown without raising, also for an integer too long to write as text

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`repr` of an integer past the digits Python writes as text (`sys.set_int_max_str_digits`) raises ValueError.

## Decision

`_shown` catches that ValueError and writes "an integer of N bits" (or the type's name) instead.

## Consequences

The message of a malformed-record refusal can always be built.

## Where

- sdk/src/tensorquill/identity.py
