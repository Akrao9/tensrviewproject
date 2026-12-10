# Series that leave at the same step are ordered by where they sit in the step, then by how far they left

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lane V4, CLI-20. Before Nov 19, 2026 a constant series' measure of departure was taken as infinite: a constant scalar moving by 1e-9 was named before a loss leaving by fifty times its line at the same step.

## Decision

Ties at the first step go to the series nearest the start of the step's own work (`_KIND_ORDER`): a block's output changes before the loss computed from it and the gradients computed from that, and the optimizer's update size and the weight check come after the optimizer's step. After step, kind and capture order, series are ordered in three groups: 0, a departure to a value that is not finite (NaN or an infinity); 1, a series that moves of itself, by its departure measured in its own early movement (`in_own_movement`, larger first); 2, a series that did not move early (a constant), by the size of its departure (larger first), having no movement to measure it in. The series' name breaks a remaining tie.

## Consequences

The first series named is the earliest cause candidate in the step, and a tiny move of a constant never outranks a large departure.

## Where

- sdk/src/tensorquill/divergence.py
