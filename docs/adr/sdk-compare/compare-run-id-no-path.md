# A run ID that holds a path is not used to name a rank settings file

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A run ID is read from a record and could hold a path, which would name a file outside the run's folder (as `find_manifest` guards).

## Decision

The rank settings of a local run are read only when `os.path.basename(run_id) == run_id`; otherwise every rank above 0 is listed as missing.

## Consequences

No file outside the folder is opened because of a record's content.

## Where

- sdk/src/tensorquill/compare.py
