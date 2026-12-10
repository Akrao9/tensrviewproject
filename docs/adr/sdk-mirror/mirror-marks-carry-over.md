# When a step ends, the mirror's marks for it carry over to it as the newest step

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The mirror tells its own stored values from the caller's by object identity (`_mirror_marks`). The newest step was the step in progress until it ended, and the row's Python numbers stay the same objects, also once copied to the CPU.

## Decision

In `_take`, when there are no marks for the newest step, the marks recorded for it while it was pending (`("pending", n - 1)`) are copied to it, so what the mirror stored there is still known as its own.

## Consequences

Under the "eval" phase, a later mirrored value can replace the mirror's own earlier value on the newest step but never a caller's.

## Where

- sdk/src/tensorquill/mirror.py
