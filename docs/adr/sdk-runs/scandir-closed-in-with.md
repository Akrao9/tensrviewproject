# An os.scandir iterator read with any() is opened in a with block

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`any(...)` stops at the first match, before the `os.scandir` iterator ends, so the iterator would otherwise be left open.

## Decision

Both scans in `runs_find` that test entries with `any` (`_is_run_folder`, and `records_folder_runs` looking for a store's run folders) open the iterator as `with os.scandir(folder) as entries:`, so it is closed there.

## Consequences

Rewriting either as a bare `any(... for entry in os.scandir(folder))` would leave the iterator open after an early stop.

## Where

- sdk/src/tensorquill/runs_find.py
