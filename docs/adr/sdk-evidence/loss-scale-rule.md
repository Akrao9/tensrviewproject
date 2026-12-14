# loss_scale_trouble reports only a long run of skips or a scale below 1 (first guesses)

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

GradScaler skips a few steps in a row at the start while it halves its initial 65,536 scale.

## Decision

Only a run of SCALE_SKIP_RUN (10) skips, or a scale below SCALE_FLOOR (1.0, where gradients overflow even unscaled), is reported. Since Dec 13, 2026 the scale counts only when it fell below SCALE_FLOOR from a higher recorded scale (loss-scale-below-one-only-after-a-fall.md).

## Consequences

The values are first guesses, not calibrated.

## Where

- sdk/src/tensorquill/evidence_common.py
