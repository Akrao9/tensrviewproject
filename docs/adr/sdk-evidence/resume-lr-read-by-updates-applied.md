# resume_lr reads the rates by updates applied only where the records show the scheduler held on a skip

Status: accepted. Dec 14, 2026.

## Context

`resume_lr_change` continues the history's last rates along their slope to the resume step when the earlier attempts ended before it, and lists the resume under `not_checked` when the resumed rate is off that line and not the run's first. Frameworks disagree on a skipped update: the Hugging Face Trainer (`_inner_training_loop`, `lr_scheduler.step()` only when `optimizer_step_was_skipped` is false), Accelerate (`AcceleratedScheduler.step` returns when an optimizer's `step_was_skipped`) and DeepSpeed (`_take_model_step` steps the scheduler only without an overflow) hold the scheduler; Lightning (`_update_learning_rates` after every batch) and a hand-written loop that calls `scheduler.step()` after `scaler.step()` move it. Under the first three, a resume after skips was listed where it continued the schedule.

## Decision

Where the step reading lists an extrapolated resume, `_continues_by_updates` reads the same steps by the updates applied before each and continues the rate per update. The reading is chosen from the records before the resume, never from the resumed rate: a skipped step whose next step, of the same attempt, kept its rate while the rate moved on the applied step next to it (each side the history holds) shows the scheduler held, for its kind of skip; one whose next rate moved refutes the reading. Every kind of skip among the steps read must have been shown held, every step from the first read to the resume must be recorded with a whole outcome, and the tolerance is the step reading's. The reading only turns a listed resume into one that continues; it raises nothing and takes no change back.

## Consequences

A resume after a skip on the last step alone, after a partial step, a caller's skip the scaler was seen to apply, a gap in the steps, or skips where the rate was flat anyway, stays listed. The FP16 ZeRO-2 framework check stays listed at its resume: read by updates its history is DeepSpeed's WarmupLR minimum twice and one step up, which the straight line from the first rate does not reach, as for an unskipped resume at step 3.

## Where

- sdk/src/tensorquill/evidence_steps.py
- sdk/src/tensorquill/evidence_rank.py
- sdk/tests/test_resume_lr_skipped_updates.py
