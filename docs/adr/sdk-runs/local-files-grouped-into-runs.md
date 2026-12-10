# How a folder's records files become runs: other writers and the gzip twin kept apart, a manifest alone is a run

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`runs_find._local_runs` groups the records files of a folder (or the files given) into runs by run ID and rank for `discover_runs`.

## Decision

A file given alone brings its rank's other writers' files with it (`sink.writers_of`), so a rank written by two processes is never read as the one file given. A `<run_id>.rank<N>.<pid>.jsonl` file is a second process that wrote rank N of the run at once with the first (`sink.JsonlSink`): it is kept apart under `other_writers`, never in `more_files`, and never read as a restart of the rank. When a folder is listed and a file is there in both forms (`x.rank0.jsonl` and `x.rank0.jsonl.gz`), the plain one is read and the gzip one is listed beside it under `other_forms`, never merged with it (as `sink.resolve_records_path` chooses); a gzip file given by name is read, as `build_evidence` of it reads it. When a folder is listed, every run manifest in it makes a run entry: a manifest whose rank 0 has not written a record yet is still a run that started.

## Consequences

A listing shows a started run with no records yet, and never double-counts a rank kept in both forms or mistakes a concurrent writer for a resume.

## Where

- sdk/src/tensorquill/runs_find.py
