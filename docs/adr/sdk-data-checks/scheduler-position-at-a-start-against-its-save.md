# A scheduler at an attempt's start is compared with the save after the step before, and with the step only where a save shows it stepped once an optimizer step

Status: accepted. Dec 11, 2026 (lane evidence).

## Context

At the first step of a resumed attempt, `resume_incomplete` compared the checkpoint's scheduler `last_epoch` with the step the attempt resumed at, and named a `position` finding when the two were more than `SCHEDULER_SLACK` (1) apart. `last_epoch` counts calls of the scheduler's `step()` (torch `LRScheduler.step` and `ReduceLROnPlateau.step`, read at v2.6.0 and v2.15.0), which is a count of optimizer steps only for a scheduler stepped once an optimizer step. Every honest resume of a scheduler stepped once an epoch (Lightning's default `interval = "epoch"`), on a plateau or every few steps raised it, and so would Accelerate's `AcceleratedScheduler`, which steps the scheduler once a process per optimizer step when batches are not split. On `155191b0`, 12 honest CPU rows at a start (Adam and SGD with momentum, each with `StepLR` stepped once in 10 steps, `ReduceLROnPlateau` and `StepLR` every 4 steps, save recorded or not), the warmup set by hand beside such a scheduler and Lightning's fit from its last checkpoint all read `scheduler/position`. A single checkpoint cannot tell a scheduler stepped once an epoch from one stepped every step and left behind: both hold a `last_epoch` below the step.

## Decision

`_scheduler_position` judges the scheduler a resume brings back, in this order:

1. A save recorded in this run with `after_step + 1` equal to the step resumed at is where the scheduler should be: a `last_epoch` other than that save's is `position` with `saved_last_epoch`, whatever the scheduler counts.
2. Else a `last_epoch` within `SCHEDULER_SLACK` of the step is taken as in place. A scheduler stepped otherwise would have to be ahead of its place to agree, which no fault seen makes.
3. Else it is compared with the step, as before, only where the newest save of the run that holds a scheduler `last_epoch` past the first `2 * SCHEDULER_SLACK` steps shows it within `SCHEDULER_SLACK` of `after_step + 1`. A scheduler stepped every k >= 2 steps is more than `SCHEDULER_SLACK` behind there.
4. Otherwise nothing is raised and the comparison is a `resume_state` entry of `not_checked` with the reason (no save holds a scheduler `last_epoch`, or the save shows it stepped otherwise). The kind then reads `unavailable` and the run `degraded`, never healthy.

No new fact is recorded. The save of the same run is the fact that tells the two kinds apart, and Lightning's callback records one at every checkpoint it writes. A scheduler's class does not tell how the loop steps it. Lightning's `interval` is not in its checkpoint (`dump_checkpoint` keeps each scheduler's `state_dict()` alone).

## Consequences

- A scheduler stepped every step and restored to the wrong place still raises where the run recorded the save it should match or any save that shows it stepped every step. The fault rows of `test_checkpoint_load_table_faults.py` hold both.
- With no save recorded, such a fault reads `not_checked` and no longer raises. A scheduler stepped once an epoch and left behind reads `not_checked` unless the save after the step before the resume is recorded.
- Records written before this change judge the same way, since they hold the same facts. A record with no scheduler `last_epoch` is compared with nothing, as before.
- `resume_lr_change` (a rate halved on purpose at a start) is not changed.

## Where

- sdk/src/tensorquill/data_checks.py (`_scheduler_position`, `_state_findings`, `ResumeState._resumed`)
- sdk/tests/test_checkpoint_load_table_healthy.py, sdk/tests/test_checkpoint_load_table_faults.py
