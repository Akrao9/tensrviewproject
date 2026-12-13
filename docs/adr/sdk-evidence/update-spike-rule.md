# update_spike reads the update applied against a rolling baseline, over the parameters both records name

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted. Changed Dec 13, 2026: the gradient norm no longer decides.

## Context

R is the largest RMS update over the parameters on a step (`update_rms`, with `init(..., updates=True)`): the RMS of `lr * m_hat / (sqrt(v_hat) + eps)`, the update the optimizer applied. Until Dec 13, 2026 the rule was that of Altenbernd et al. (arXiv 2604.00726, eqs. 8 to 13): a step was flagged when R changed by more than `baseline / (UPDATE_ALPHA * sqrt(rise))`, with `rise` how far the pre-clipping total gradient norm rose, and a norm that did not rise flagged nothing. The CPU validation campaign of Dec 12, 2026 (`sdk/examples/validate_detectors.py`, rows 04-pos-lr and 04-confounder-large-grad-clipped) found that a learning rate 100 times too large on a step whose gradient norm fell was flagged a step late, at the return, and that a large gradient clipped before the optimizer, whose applied update stayed of ordinary size, lowered the bound under an ordinary change and was flagged. The paper takes the baseline mean once, over the run's learning-rate warm-up, which a reader of the records does not know.

## Decision

A step is flagged when R grew from the step before by more than `baseline / UPDATE_ALPHA` (20 times the usual change), whatever the gradient norm did, where `baseline` is the mean change over the last UPDATE_WINDOW (100; the `update_window` option) steps that could be compared and were within the limit. A fall past the limit is not flagged: without the rise to gate it, every scheduled decay of the learning rate and every return after a jump would read as a spike. A change past the limit stays out of the baseline either way. A large gradient whose update stayed within the limit is `grad_spike`'s to report. UPDATE_ALPHA and UPDATE_WINDOW kept their values. R on both sides, and the gradient totals the incident reports (`_split_totals`), are taken over the parameters both records name (L13, Nov 20, 2026): a parameter recorded from a later step on (unfrozen after `init`) or left out of a record is not a jump; records that share no parameter are not compared and their change joins no baseline. The total split assumes one clip call scaled every gradient by one factor (WAVE_AE_CONTRACT.md section 1): with more than one, the pair is not compared and joins no baseline; since the totals no longer decide, such a pair could now be compared, which is left for a later change. The learning rates at the flagged record and the one compared are carried where present (rules contract part 4); the rule does not read them. The caller's `grad_norms` map is copied, not kept, between feeds.

## Consequences

A mean frozen after a fixed number of steps flagged a clean toy run whose warm-up was longer than it; the mean of the last steps did not (Decisions: "update_spike"). On the CPU toy of `sdk/tests/test_update_size.py` (four seeds, with and without clipping at 1, Dec 13, 2026) the worst clean step reached 0.22 of the limit; a gradient times 10^4 on one weight there moved that weight's update a few learning rates, under the limit, and is reported by `grad_spike` alone, where both kinds were raised before.

## Where

- sdk/src/tensorquill/evidence_common.py
- sdk/src/tensorquill/evidence_gradients.py
