# The best checkpoint the Trainer loads at the end is recorded as a load inside the attempt

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

With `load_best_model_at_end`, the Trainer loads the best checkpoint's weights (`_load_best_model`) after the last step and before `on_train_end`.

## Decision

`on_train_end` records `checkpoint_files(best, event="load")`, a load inside the attempt, recorded on the last step (`after_step`) at close.

## Consequences

The run's record shows the final weights are not the last step's.

## Where

- sdk/src/tensorquill/huggingface.py
