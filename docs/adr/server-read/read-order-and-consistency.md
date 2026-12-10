# Reads are ordered so answers do not depend on fetch timing or a store changing underneath

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Parts are fetched several at once and the store may change during a read.

## Decision

Router counts read parts in step order because the number of experts is taken from the first counts read, so the answer does not depend on which fetch ends first. A store that changed between the counting and reading passes (more points than counted) makes the read start again, held. Scalars objects found out of step order are read whole and sorted from then on: held compact (a step, a number and its place, SORTED_POINT_BYTES), stably sorted by step so a step's points keep their row order, which is the writer's `seq` order, and each given `first + its row` as `seq`, which orders it among this and every other object of the attempt since their ranges do not meet. A document is fetched with if_match on the version checked, or fails, so a body never mixes two versions; a local file is checked to still be the version opened before its copy starts.

## Consequences

A rewritten document mid-read is an error, not a mixed body.

## Where

- server/src/read/buckets.rs
- server/src/read/router_counts.rs
- server/src/read/scalars.rs
- server/src/read/series.rs
- server/src/read/stream.rs
