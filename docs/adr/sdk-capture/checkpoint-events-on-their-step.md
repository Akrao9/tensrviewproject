# Checkpoint saves go on the step they follow and loads snapshot every optimizer around the next step

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Until Dec 5, 2026 the optimizer snapshot around a load was taken at the first load of a process only, so a second load in one attempt was judged without it. A checkpoint can hold more than one optimizer (a GAN's; lane H1, round 3).

## Decision

A save is recorded on the step it follows, which is still in the ring also when it filled the ring (`_commit` keeps the newest step back until the next one ends). The ring is empty only before the first step or after an explicit `flush()` with no step since; the save then waits for the next step's record (its `after_step` still names the step it followed), and is not written if the session closes first: no record is invented. At every load the optimizer's entries and step counter around the next step are taken (`_snapshot_due`), and, where the checkpoint holds several optimizers, each that steps before the lead's second step after the load, keyed by the optimizer, its entries before the step.

## Consequences

Every load is judged with its snapshots.

## Where

- sdk/src/tensorquill/capture.py
