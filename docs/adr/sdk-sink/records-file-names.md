# How a records file is named and read back

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`init` writes `<run_id>.rank<N>.jsonl`. Run IDs may hold dots (`run-slurm1234.0`). The gzip form came with lane GZ.

## Decision

A process that finds that file locked by another writer of the same run ID and rank writes `<run_id>.rank<N>.<pid>.jsonl` (`JsonlSink`). The name is read from the right, and the rank and the pid are ASCII digits only, so `x.rank0.bak.jsonl`, a copy, is no records file of `init`'s. The gzip form (`init(compress="gzip")`) is the same name with `.gz` after it. Both forms share one stem (`records_stem`), so the files beside a records file keep their names whatever its form: `<stem>.end.json`, `.stop.json`, `.beat.json`, `.offset`, `.settings.json` and `.evidence.json`. A folder holding both forms of one rank's file (a copy made by hand, as `gzip -k` makes one) is read from the plain one, and every reader that lists the folder says so; the two are never merged. `RECORDS_SUFFIXES` lists the longer suffix first so a gzip name is read as one.

## Consequences

Every reader agrees on which files are records files and which plain file a gzip twin stands beside.

## Where

- sdk/src/tensorquill/sink.py
