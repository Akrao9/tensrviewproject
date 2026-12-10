# update_spike follows Altenbernd et al. with a rolling baseline, over the parameters both records name

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The rule of Altenbernd et al. (arXiv 2604.00726, eqs. 8 to 13). R is the largest RMS update over the parameters on a step (`update_rms`, with `init(..., updates=True)`). The paper takes the baseline mean once, over the run's learning-rate warm-up, which a reader of the records does not know.

## Decision

A step is flagged when R changed from the step before by more than `baseline / (UPDATE_ALPHA * sqrt(rise))`, where `rise` is how far the pre-clipping total gradient norm rose (a norm that did not rise flags nothing) and `baseline` is the mean change over the last UPDATE_WINDOW (100; the `update_window` option) steps that could be compared and were not flagged. R on both sides, and the gradient totals (`_split_totals`), are taken over the parameters both records name (L13, Nov 20, 2026): a parameter recorded from a later step on (unfrozen after `init`) or left out of a record is not a jump; records that share no parameter are not compared and their change joins no baseline. The total split assumes one clip call scaled every gradient by one factor (WAVE_AE_CONTRACT.md section 1): with more than one, the pair is not compared and joins no baseline. The learning rates at the flagged record and the one compared are carried where present (rules contract part 4); the rule does not read them. The caller's `grad_norms` map is copied, not kept, between feeds.

## Consequences

A mean frozen after a fixed number of steps flagged a clean toy run whose warm-up was longer than it; the mean of the last steps did not (Decisions: "update_spike"). UPDATE_ALPHA is 0.05.

## Where

- sdk/src/tensorquill/evidence_common.py
- sdk/src/tensorquill/evidence_gradients.py
