# Three TENSORQUILL_ names used in tests are left out of KNOWN on purpose

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`environment.KNOWN` lists every `TENSORQUILL_*` name a part of the project reads or sets; an unknown one is warned about once a process.

## Decision

TENSORQUILL_PINNED (an overhead arm's setting quoted as data in tests/test_overhead_harness.py), TENSORQUILL_SERVER (cleared from a child's environment in tests/test_example_scripts.py) and TENSORQUILL_NAME (cleared in tests/test_docs_pages.py) are not in KNOWN, since nothing reads them and a warning for one is right for a user.

## Consequences

A user who sets one of these gets the unknown-name warning.

## Where

- sdk/src/tensorquill/environment.py
