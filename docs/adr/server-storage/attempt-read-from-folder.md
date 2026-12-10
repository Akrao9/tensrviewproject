# A part's attempt is read from its own folder, never the path above it or its column

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Until Nov 19, 2026 the first `attempt=` anywhere in the path was taken, so a folder above the store root that looked like a partition could name it.

## Decision

The attempt is the partition directly under the rank's folder, read relative to it. For proofs, an `attempt` column that is absent or not Int64 is reported missing and the folder's attempt is taken, since the folder names the attempt the object was written for; nothing of the proof rests on the column.

## Consequences

A store placed under a folder named like a partition reads correctly.

## Where

- server/src/storage/listing.rs
- server/src/storage/proofs.rs
