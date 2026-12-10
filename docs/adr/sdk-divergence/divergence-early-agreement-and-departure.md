# compare decides early agreement and departure from rules chosen against GPU noise and sparse series

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

divergence.py's module docstring gives the rule (early steps, the line, SUSTAIN, STAY_SHARE). Run-to-run noise on a GPU puts a series out of agreement for a few records and back. A series recorded less often than every step (weight norms, every 50) has few samples inside the early steps. Before Nov 18, 2026 a stand-in sample at which the runs already differed was taken as agreement, and a parameter frozen between the early steps and the second weight check was never named; weight norms judged on two noisy samples named a wrong step. Series that do not move early (a zero fraction that stays 0) are the same in any two runs.

## Decision

A series that left must also be out on `STAY_SHARE` (0.5) of its common records from that step to the end. When every series is identical in the early steps, a series needs `MIN_EARLY_SAMPLES` (2): its first samples stand in, always for its own movement, and for the runs' early agreement only while the runs are still the same there; a stand-in sample at which they differ is where they part, so it and every sample after it is judged. When the runs differ at all in the early steps, a series needs samples on half of them (`EARLY_STEPS // 2`), or it is not compared. In the pairing vote, series that do not move early vote only when nothing moves. The runs were the same on every series up to `early_last`, so a stand-in sample after it counts as their agreement only while they are still the same there.

## Consequences

Brief GPU noise is not called a departure; sparse series are judged without naming a wrong step; constant series cannot make unpaired runs look paired.

## Where

- sdk/src/tensorquill/divergence.py
