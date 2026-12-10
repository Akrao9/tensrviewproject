# A file's records refusal is cached in the process while the file stays the same

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Finding a refusal reads the file whole (`evidence.records_refusal`), and the MCP server lists the runs at each call.

## Decision

`_REFUSALS` holds each file's refusal by its absolute path, kept while its device, inode, size and change times are the same (`_REFUSALS_MOST`, 4096 files, the oldest dropped first).

## Consequences

A refused file is read once in a process, not at every listing.

## Where

- sdk/src/tensorquill/runs_ranks.py
