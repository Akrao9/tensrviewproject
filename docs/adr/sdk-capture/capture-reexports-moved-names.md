# capture.py imports back every name moved into capture_stats, capture_routers, capture_transfer, capture_files and capture_options

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

On Dec 7, 2026 the large modules were divided by moving code only. Hooks and statistics went to capture_stats.py, routers to capture_routers.py, transfers to capture_transfer.py, file helpers to capture_files.py and option checks to capture_options.py.

## Decision

capture.py imports each moved name back from its new module, so that every name it gave before the division can still be imported from tensorquill.capture.

## Consequences

Imports and patches that name tensorquill.capture keep working. Many of these names are private and unused in capture.py itself, so a linter or a reader may take the imports for dead code; removing one breaks the code and tests that import it from capture.py.

## Where

- sdk/src/tensorquill/capture.py
