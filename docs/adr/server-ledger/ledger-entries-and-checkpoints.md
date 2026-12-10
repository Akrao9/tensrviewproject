# How ledger entries, checkpoints and seen findings are kept

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Each attempt's ledger is a numbered, create-only chain of deltas and checkpoints.

## Decision

An append whose additions held something, all of it held already, writes nothing, while an empty append still writes an entry, as it did before. A file key the window holds, or one these additions already hold, is dropped when its facts are the same and refused when they differ. A checkpoint holds the findings since the previous checkpoint (the deltas' since the newest checkpoint, then this entry's); older findings stay in the checkpoints before, and the totals count them all. So only when the newest checkpoint is the first is every finding in the state, and the `seen` set complete. A walk back over previous checkpoints yields to the runtime before each step, because a long walk over a store that answers at once would otherwise never wait, starving other tasks and a caller's timeout.

## Consequences

Findings are deduplicated against older checkpoints only after `load_seen` reads them.

## Where

- server/src/ledger.rs
