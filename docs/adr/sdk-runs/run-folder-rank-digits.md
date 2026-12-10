# A folder counts as a store run folder by its manifest, its watchdog.json, or a rank=<n> folder read as the evidence readers read it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Bug DET-17 (lane X5): in the runs listing any folder whose name began `rank=` made its parent a run folder.

## Decision

`runs_find._is_run_folder` returns True for a folder holding the store manifest (`manifest.STORE_MANIFEST`) or `watchdog.json`, or a sub-folder whose name `evidence.rank_number` accepts: `rank=<n>` with ASCII digits only, the one test every reader of the name uses.

## Consequences

A folder named `rank=x`, or `rank=` followed by other scripts' digits, does not make its parent a run folder in the listing, as it is not a rank folder to the evidence readers.

## Where

- sdk/src/tensorquill/runs_find.py
