# A world_size above MAX_EXPECTED_RANKS is not expanded into a list of expected ranks

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`world_size` names the ranks a job should have; a bogus huge value could make a reader build an enormous list.

## Decision

Only a world size in 1..`identity.MAX_EXPECTED_RANKS` (100,000) is expanded. The number is the server's `watchdog::MAX_RANKS` (server/src/watchdog.rs:292), and the two must stay equal.

## Consequences

A larger value is ignored for expansion instead of being trusted.

## Where

- sdk/src/tensorquill/evidence_all_ranks.py
