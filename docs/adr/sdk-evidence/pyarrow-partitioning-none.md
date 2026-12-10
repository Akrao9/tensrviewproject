# Parquet parts are read with partitioning=None

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Left to itself, pyarrow before version 22 reads `rank=<n>` and `attempt=<n>` out of the store's folder names as dictionary columns that clash with the file's own `rank` and `attempt` (seen with pyarrow 21.0.0).

## Decision

`_read_part` calls `pq.read_table(path, partitioning=None)`: the part's own columns only.

## Consequences

Removing the argument breaks reading on pyarrow 21.

## Where

- sdk/src/tensorquill/evidence_records.py
