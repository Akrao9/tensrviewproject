# Before its first batch a rank is judged by its heartbeat work counter, with a threshold of at least three beats and the start limit counted from its last sign of work

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Before the first stored batch there is no time between batches; the server sees the rank's work counter only once a heartbeat (15 s in the tests).

## Decision

The silence threshold before the first batch is a multiple of the time per step as the work counter showed it, and never under three heartbeat intervals: with a floor of 2 s a healthy rank would otherwise be silent between any two beats. When steps are slower than the floor (a step every 400 s), the time to the first step as the server saw it through its beats (5 x 410 s) sets the threshold, so the waits between steps are not stops. Work in another phase before the first step is a sign of work and not a step: Lightning's sanity validation ticks in `eval` (1,000 s in the test) before `train` and a first step that takes long; the ticks keep the rank `starting`, and the start limit counts from the last of them.

## Consequences

A slow job or one with a pre-training validation is not called stalled while its counter moves; a rank that stops after it is still caught.

## Where

- server/src/watchdog/tests.rs
