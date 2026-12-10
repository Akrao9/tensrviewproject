# The end message's keys can never refuse a batch

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The end message adds `end_version` and `rank_end` to a batch's metadata. A server older than those keys takes any value there, since its metadata reader ignores unknown keys.

## Decision

The main metadata pass does not read the end keys: it reads the metadata as a server older than them does, so nothing in them can refuse a batch. `end_keys` reads them separately and leniently.

## Consequences

A malformed end message never costs the batch's rows.

## Where

- server/src/ingest.rs
