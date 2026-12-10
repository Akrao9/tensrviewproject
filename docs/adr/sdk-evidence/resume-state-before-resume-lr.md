# A resume row is given to the checkpoint-state rule before the learning-rate rule

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`_resume_row` feeds both resume rules (`data_checks.ResumeState` and `_ResumeLr`) each step's last row.

## Decision

`self.resume_state.row(...)` is called first, then `self.resume_lr.row(..., self.resume_state.placed)`: a checkpoint load inside the attempt places the learning rate's comparison, so the rate rule must see where the state rule placed it.

## Consequences

Swapping the two calls would compare the learning rate against a place not yet updated for that row.

## Where

- sdk/src/tensorquill/evidence_rank.py
