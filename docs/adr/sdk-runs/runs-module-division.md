# runs.py is divided into runs_* modules in a fixed import order and re-exports every name

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Dec 6, 2026: the code of `runs.py` was divided by moving code only.

## Decision

The modules, in order: `runs_scan` (a records file read at its ends and scanned between), `runs_ranks` (a local run's ranks), `runs_find` (finding runs, and one run by ID or name for `compare`), `runs_freshness` and `runs_not_stored` (what a row says beside its result), `runs_rows` (one row a run) and `runs_listing` (`list_runs` and the printed listing). Each imports only modules listed before it, and never `runs`. `runs.py` keeps the docstring, which `tensorquill runs --help` prints, and the command line, and gives every name of those modules as it gave them when it held them.

## Consequences

A test that replaces a name must replace it in the module whose code reads it, not on `runs`.

## Where

- sdk/src/tensorquill/runs.py
