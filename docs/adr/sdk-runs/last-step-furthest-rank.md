# A shared file's last step is the furthest rank's, not the last line's

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

In a file of several ranks the last line is one rank's, and another rank may be ahead of it.

## Decision

`_local_shared_file_row` takes the highest of the ranks' last steps (`last_steps`), as for a run of several files or a store, and the last line's step only when none was read.

## Consequences

A shared file's row is not held back by whichever rank wrote last.

## Where

- sdk/src/tensorquill/runs_rows.py
