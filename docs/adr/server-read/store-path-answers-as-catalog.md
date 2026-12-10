# The read API's store path answers as the catalog does, including duplicate JSON keys

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A run can be answered from the catalog or straight from the store (while the catalog builds, or for a run it lacks); both must give the same answer.

## Decision

A rank's report counts only when it reads, as the catalog keeps only a report it could read. A run whose documents the store refuses is left out (its cause logged), as the catalog leaves out a run its build could not read; a store that refuses every run is the store's failure. Every run folder is a run, with or without run.json and watchdog.json, as the catalog lists it (a build or an event of the run makes its row). In JSON read by the read API, a key named twice keeps its first place and its last value, as Python's json reads it into a dict (the SDK's readers are the reference) and as serde_json's map keeps the last value, so a document reads the same on both paths. A small object is searched in place; past 16 keys an index of key places is kept.

## Consequences

Switching between catalog and store path changes no answer.

## Where

- server/src/read/json.rs
- server/src/read/runs.rs
