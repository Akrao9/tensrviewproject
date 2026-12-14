# update_spike measures a flat history against its level, with float32's spacing as the tolerance

Status: accepted. Dec 13, 2026.

## Context

`update_spike` flags a step whose largest RMS update grew by more than `baseline / UPDATE_ALPHA`, where `baseline` is the mean step-to-step change over the last UPDATE_WINDOW comparable steps (see update-spike-rule.md). The audit of Dec 13, 2026 reproduced, with a real AdamW loop on the CPU (one weight, a constant gradient, `betas` of 0), that a constant update of 0.001 for 105 steps followed by 0.1 at step 105 raised nothing while the kind read `checked`: every change was 0, so the baseline was 0 and the code gave no limit. The same run with a learning-rate jitter of 10⁻⁶ in the history was raised at 105. Under Adam's default `betas` a constant gradient writes updates that differ by about one float32 spacing; that noise was the baseline, so a rise of 8 percent (an unclipped gradient 1000 times too large, which Adam's normalisation all but absorbs) was flagged.

## Decision

When `baseline` is no more than FLAT_TOLERANCE (2⁻²³, float32's machine epsilon, the precision of the update sizes the capture writes) times the update before (`was`), and `was` is above zero, the history is flat and the limit is `was / UPDATE_ALPHA`: the level stands for the usual change, and a step is flagged when the update grew by more than 20 times the level before. No new tuned number: the factor is the rule's own, and the tolerance is the precision of the values. Otherwise the rule is unchanged: a history with spread uses `baseline / UPDATE_ALPHA`, and a zero baseline below a zero level still gives no limit, so the first positive update after updates of zero joins the baseline and is judged by the existing path from then on. The incident carries `flat_history: true` when the flat limit flagged it, and the summary line says "against a flat history" in place of the usual change.

## Consequences

Reproduced after the change: flat then 100 times raises at the jump's step; flat then flat raises nothing; the 10⁻⁶ jitter raises at 105 as before, against its own spread; a step up of 2 or 10 times after a flat history, a linear warm-up and a clipped gradient spike raise nothing; SGD still reads `unavailable`. On a history whose mean change is within one float32 spacing of the level, every rise of less than 21 times the level is now passed over, where the old limit (20 times that noise) flagged nearly any rise: an unclipped gradient spike that moved Adam's update by 8 percent was raised before and is `grad_spike`'s alone now. A history whose noise averages more than one spacing is judged by its spread as before, so the classification depends on the rounding of the platform that wrote the records. `tests/test_update_spike_flat_history.py` pins it with records one and two spacings apart. Updates of zero followed by a ramp are still raised at the ramp's second step through the existing path, as before this change, and a staircase of two step-ups of 2 times after a flat history is raised at the second, as before: the first step-up's change becomes the baseline. Neither is new and neither is changed here. The recorded GPU captures with update statistics (rows 04 and the FSDP checks of Dec 13, 2026) read as before.

## Where

- sdk/src/tensorquill/evidence_gradients.py
- sdk/src/tensorquill/evidence_summary.py
- sdk/tests/test_update_spike_flat_history.py
