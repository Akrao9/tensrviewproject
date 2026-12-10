# A status written by an older server is restored with the safe default for each field it lacks, and one without restart is not taken up

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Fields were added to the status's `restart` carry over time; a restarted server may read a file written before a field existed.

## Decision

A status written before `stepped` and `step_seconds` were kept is still taken up, as a rank that has not stepped: the start limit from the restart. A status written before `attempt_without_steps` was kept restores as an attempt that has stored steps. A status an older server wrote has no `restart` at all and is not taken up (`restore` returns false); the run is watched afresh when a rank connects.

## Consequences

Upgrading the server over a live run does not lose it or make it fail to restore; a field missing from an old file never makes a rank look healthier than the start limit allows.

## Where

- server/src/watchdog/tests.rs
