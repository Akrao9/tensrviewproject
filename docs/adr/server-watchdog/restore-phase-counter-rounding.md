# A restored counter age within the rounding of the phase age is taken as moved with the phase

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

RS07. A beat that opens a phase and brings a rise of the counter sets both clocks to one instant, and `pause_is_alive` asks which came first. The status keeps the phase's age to the tenth of a second and the counter's to the thousandth, so an age that rounded up made the counter look as if it moved inside the pause: a pause read `silent` after a restart that read `paused` without one.

## Decision

When restoring, a counter younger than the phase by no more than PHASE_ROUNDING (0.051 s) moved with it: `work_moved` is set to `phase_since`. Two beats are seconds apart, never 51 ms.

## Consequences

Held by the RS07 test at server/src/watchdog/tests.rs:2162; PHASE_ROUNDING's doc gives the half-tenth plus half-thousandth.

## Where

- server/src/watchdog/progress.rs
