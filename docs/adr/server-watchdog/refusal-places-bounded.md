# Refused batches are remembered by where they begin in their source, at most REFUSALS_KEPT places, and a full let-go rank does not wake for an unknown source

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A refused batch is counted by its lowest place (start, line) in its source. A folder's reader sends a gzip span's batch from its first member's first line (for example [100, 0]), and after a refusal it puts a line of a later member alone (for example [200, 3]).

## Decision

A batch that begins at or before the furthest place refused for its column and source is the same bytes sent again and is not counted. At most `REFUSALS_KEPT` places are kept a rank. Once a settled rank let go of has filled `REFUSALS_KEPT` places, a refusal from an unremembered source past the cap is treated as nothing new, so it does not wake the run.

## Consequences

Past the bound a live rank's count can be over, never under; a settled run let go of is not woken repeatedly by a sender inventing new sources.

## Where

- server/src/watchdog/tests.rs
