# How folder rows treat a run the server let go of

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Folder rows (`FolderRows`, `idle_release`) may arrive for a settled run the server let go of; streams never get this treatment. Provenance: lane FR-4 rounds 4, 5 and 6.

## Decision

For a folder's rows the run is pinned in memory for the whole batch, so what is remembered of it, or recalled from the store, is what the batch is judged against and what brings it back (until round 6 another folder's recall could push it out between). A run neither held nor remembered whose settled status is on the store is read first (`recall`), before the buffer is held, so the cap on what is remembered bounds memory, not what a replay does. Under the rank buffer lock, from memory alone, rows that store nothing new (all not newer: a reader that starts again behind what is stored) are acknowledged and tell the watchdog nothing, as a look with nothing new does; rows that are new bring the run back (`come_back`, then the watchdog is told), every rank with it, in one step (`told`) before the flush, so a flush that fails cannot lose the news.

## Consequences

Replaying a folder does not resurrect finished runs, and new rows are never lost to a failed flush.

## Where

- server/src/ingest/accept.rs
