# loss_scale_trouble reports only a long run of skips or a scale below 1 (first guesses)

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

GradScaler skips a few steps in a row at the start while it halves its initial 65,536 scale.

## Decision

Report ten consecutive scaler skips or a nonpositive scale. A positive scale below 1 triggers the rule only after a higher recorded scale. See [the amended loss-scale rule](loss-scale-below-one-only-after-a-fall.md).

## Consequences

The values are first guesses, not calibrated.

## Where

- sdk/src/tensorquill/evidence_common.py
