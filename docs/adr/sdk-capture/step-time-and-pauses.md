# A step's step_time leaves out pauses that ended before the step ended; a committed step ends any pause still under way

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

With `data_wait`, `set_phase` marks pauses (a phase other than "train") whose time is left out of the next step's `step_time`. A callback can leave a phase behind when it misses its end.

## Decision

In `_commit`, a pause that ended before this step did is left out of its `step_time` (`_paused_seconds`). One still under way when the step ends (a phase a callback left behind) ran this step's training, so it counts, and the `set_phase("train")` that follows does not end it as a pause (`_pause_began` is cleared first). A committed training step is training stepping: whatever pause was announced is over, so `_commit` sets the phase back to "train", which also clears a phase left behind by a callback that missed its end.

## Consequences

A phase left behind by a callback cannot silence hang detection or remove time from step_time past the next committed step.

## Where

- sdk/src/tensorquill/capture.py
