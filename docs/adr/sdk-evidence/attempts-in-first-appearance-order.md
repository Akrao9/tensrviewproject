# repeated_steps takes a rank's attempts in the order they first appear, not sorted

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`_RepeatedSteps` keeps, per rank, a map of attempt to steps; `_work_out` decides which later attempts restarted the numbering by comparing each with the first attempt. Attempt order follows contract 1 (the attempts in the order they first appear in the records), as `evidence_rank` puts records in that order (`in_attempt_order`).

## Decision

`order = list(steps)` relies on the map's insertion order, which is the order the attempts first appear; the attempts are not sorted by number or start.

## Consequences

The first attempt by appearance is the one later attempts are compared with to find a restarted numbering.

## Where

- sdk/src/tensorquill/evidence_steps.py
