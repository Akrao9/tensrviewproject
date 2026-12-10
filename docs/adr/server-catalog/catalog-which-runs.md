# Which store folders and events count as runs in the catalog

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The read API and ingest share one rule for a run ID, `read::possible_run_id` (ingest takes run IDs by it since Dec 2, 2026). An object store written before then can hold a run ID longer than a folder name allows.

## Decision

A build sweeping all runs keeps only the folders `possible_run_id` accepts, and the event path skips an event whose run ID it refuses, so both paths apply one rule. Every run the store holds any object of is inserted as a run row (INSERT OR IGNORE) on its first event, before its first status or manifest, as a build lists it.

## Consequences

The catalog built from a sweep and the catalog fed by events hold the same set of runs.

## Where

- server/src/catalog/build.rs
- server/src/catalog/writer.rs
