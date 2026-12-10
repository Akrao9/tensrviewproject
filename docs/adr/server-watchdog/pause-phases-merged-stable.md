# The run's merged pauses keep the same phases at every pass

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Pauses are merged over ranks: the longest of each phase sizes the recommended threshold. Until Nov 19, 2026 the run's `last` was the highest rank's pause rather than the one that ended last.

## Decision

At most PHASES_KEPT phases are kept by name: the first met in rank order and, within a rank, in the order of their names (BTreeMap), so every pass keeps the same ones. The last is the pause that ended last of any rank.

## Consequences

PHASES_KEPT's doc gives the bound and Pauses::add's doc the last-ended rule.

## Where

- server/src/watchdog/status.rs
