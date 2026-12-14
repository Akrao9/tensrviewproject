# resume_lr reads the rates by updates applied only where the records show the scheduler held on a skip

Status: accepted. Dec 14, 2026.

## Context

`resume_lr_change` continues the history's last rates along their slope to the resume step when the earlier attempts ended before it, and lists the resume under `not_checked` when the resumed rate is off that line and not the run's first. Frameworks disagree on a skipped update: the Hugging Face Trainer (`_inner_training_loop`, `lr_scheduler.step()` only when `optimizer_step_was_skipped` is false), Accelerate (`AcceleratedScheduler.step` returns when an optimizer's `step_was_skipped`) and DeepSpeed (`_take_model_step` steps the scheduler only without an overflow) hold the scheduler; Lightning (`_update_learning_rates` after every batch) and a hand-written loop that calls `scheduler.step()` after `scaler.step()` move it. Under the first three, a resume after skips was listed where it continued the schedule.

## Decision

Where the step reading lists an extrapolated resume, `_continues_by_updates` reads the same steps by the updates applied before each and continues the rate per update. The reading is chosen from the records before the resume, never from the resumed rate: a skipped step A whose next step B, of the same attempt, kept its rate shows the scheduler held, for its kind of skip, only where the two steps before A and the two from B on are applied, all of A's attempt with their rates recorded before the resume, and the rate moved on each of those four updates; one whose next rate moved refutes the reading. Every applied step among the steps read must have moved the rate, every kind of skip among them must have been shown held, every step from the first read to the resume must be recorded with a whole outcome, and the tolerance is the step reading's.

A rate equal across a skip is what a held scheduler gives, and also what a scheduler that moved on the skip gives where the schedule is flat (a stair, a constant). The two differ only where the schedule is seen moving on every update around the skip. A schedule in stairs of two steps or more has a flat change at least every other change, so at least two of the five changes from A - 2 to B + 2 are flat; only one of them, A's, is on a skip, so one falls on an applied step and the witness is refused, wherever the stairs begin and whatever their length. A first version of Dec 14 asked for one moving applied step on each side the history held and read wrong rates clean on stairs of two to four steps under Lightning's order with the skips on a stair's first step (117 of the 7,533 cases of the review's sweep, the worst 14% above the true rate); none of the sweep reads otherwise than the step reading alone now (`test_no_stair_of_the_reviewers_sweep_reads_cleaner_than_before`). What remains: a schedule flat for exactly the one skipped step and moving on every update around it cannot be told from a held one; no common scheduler is shaped so. The reading only turns a listed resume into one that continues; it raises nothing and takes no change back.

## Consequences

A resume after a skip on the last step alone, a skip two steps before the resume with nothing after it, skips at the start of a run (a GradScaler calibrating its scale) with nothing before them, a run of consecutive skips with no isolated skip beside moving updates, a partial step, a caller's skip the scaler was seen to apply, a gap in the steps, or any flat on an applied step among those read stays listed. The FP16 ZeRO-2 framework check stays listed at its resume: DeepSpeed's WarmupLR gives its minimum twice, a flat on an applied update before the skip, and read by updates its history would be that of an unskipped resume at step 3, which is listed too.

## Where

- sdk/src/tensorquill/evidence_steps.py
- sdk/src/tensorquill/evidence_rank.py
- sdk/tests/test_resume_lr_skipped_updates.py
