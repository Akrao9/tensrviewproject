# Duration flags are capped at ten years, also once multiplied

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A duration longer than about ten years cannot always be added to the clock.

## Decision

Every duration flag takes at most ten years (315,360,000 s; 87,600 h). The watchdog seconds are also taken three times for the status refresh, so a value valid alone (2e8 s) is refused once tripled. The keep-alive flags are bounded too: huge values made every Flight connection panic in hyper (its PING deadline overflowed the clock).

## Consequences

The unit tests in main.rs hold each bound.

## Where

- server/src/main.rs
