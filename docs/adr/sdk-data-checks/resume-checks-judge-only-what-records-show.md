# The resume and in-attempt load checks judge only what the records show, in the order a resume is judged

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

(A checkpoint loaded inside an attempt is judged before that row's own values join the history) A load on a later row of an attempt is a rollback in the same process; a resume (a new attempt) is judged at its first row against the history before it. (An optimizer restored with no state from a checkpoint that held none is not flagged empty) A checkpoint taken before the first step holds an optimizer with no state (round 5 of lane H1). After the next step the live optimizer has state. (A loss scale reads as reset only where it is back at the run's first value after it had moved) A GradScaler grows only after 2,000 clean steps, so for long stretches the scale reads the same at any place. (Only global_step places a checkpoint load by itself) A checkpoint's counters come from `checkpoint_manifest`'s `counters` or a folder's `trainer_state.json`. `global_step` is Lightning's and the Hugging Face Trainer's count of optimizer steps done, which is the step a load resumes at. `epoch` is never a step count. The other counters are a caller's own, whose sense (done or next) is not known. (A model component not found in a checkpoint reads not_identified, not missing) Which entry of a checkpoint is the model's state is found by a rule over names and keys, which can miss one that is there (STEP_AND_EVIDENCE_CONTRACT.md section 4, now in planning/contracts).

## Decision

(A checkpoint loaded inside an attempt is judged before that row's own values join the history) In `ResumeState.row`, `_loaded_inside` runs before the row's loss scale and learning rate are added to `scales` and `lrs`, as for a resume. (An optimizer restored with no state from a checkpoint that held none is not flagged empty) When the live optimizer had no entries before the step and has some after, `empty` is found only when the checkpoint's optimizer held entries; a checkpoint with zero entries restored just that. (A loss scale reads as reset only where it is back at the run's first value after it had moved) A reset is judged only when the checkpoint holds a scaler, the scale equals the run's first, and some earlier step's scale differed from it; elsewhere nothing needs comparing. (Only global_step places a checkpoint load by itself) `EXACT_COUNTERS` = ("global_step",) places a load alone; `NEAR_COUNTERS` ("step", "iteration", "steps", "global_steps") place nothing alone; `epoch` is not read as a step. (A model component not found in a checkpoint reads not_identified, not missing) When the model is not found among the components, the finding is `not_identified`; `missing` stays for the other components.

## Consequences

(A checkpoint loaded inside an attempt is judged before that row's own values join the history) The row's own scale and learning rate are never compared with themselves. (An optimizer restored with no state from a checkpoint that held none is not flagged empty) Resuming from a checkpoint saved before training started raises no `resume_incomplete` for the optimizer. (A loss scale reads as reset only where it is back at the run's first value after it had moved) A resume early in a run, before the scale ever moved, never reads as a reset. (Only global_step places a checkpoint load by itself) A load with only a caller's own counter and no recorded save is unplaced (`UNPLACED`), and what needs the place is listed under not_checked. (A model component not found in a checkpoint reads not_identified, not missing) A checkpoint whose model entry has an unusual name is not reported as lacking the model.

## Where

- sdk/src/tensorquill/data_checks.py
