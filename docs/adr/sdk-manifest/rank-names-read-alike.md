# Every module reads rank numbers in file and folder names the same way: ASCII digits, run ID read from the right

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A rank's records file is `<run_id>.rank<N>.jsonl`, or a second writer's of the same rank `<run_id>.rank<N>.<pid>.jsonl` (`sink.JsonlSink`, lane AQ-2), and either may be gzip (`.jsonl.gz`, lane GZ). The run ID may hold dots. A store's rank folders are `rank=<n>` in ASCII digits as the server writes them. DET-17 (lane X5): `isdecimal()` took `rank=٣` for rank 3.

## Decision

`manifest._RANK_FILE` reads a name from the right with ASCII digits only, as `sink.records_file_parts` does (lane AR-6). `manifest_candidates` uses the one reader of `rank=<n>`, `evidence.rank_number` (now in `evidence_records.py`), imported inside the function because `evidence` imports this module.

## Consequences

Every module reads a store's folders and the records files alike; a non-ASCII digit is no rank.

## Where

- sdk/src/tensorquill/manifest.py
