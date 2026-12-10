# The Hugging Face callback marks evaluation and save as pauses from the Trainer's flow flags and ends them on the right event

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The Trainer has no event before an evaluation or a save, only after; its flow callback sets `control.should_evaluate` / `should_save` at the end of the step or epoch, just before it does them. With `eval_on_start` the Trainer evaluates right after `on_train_begin`, before any step. With no step in memory a value logged under "eval" is left out; the tracker mirror's copy of the baseline lands on step 0's own record, outside "eval" (wave AL contract, section Q5). An "eval" phase still set when a training step begins would send that step's loss to the step before (`Session.log`). A dictionary `eval_dataset` is evaluated one dataset after the other, each ending with its own `on_evaluate`.

## Decision

The pause begins when the flow flags are seen; this relies on the flow callback running before this one, as it does by default. `eval_on_start`'s evaluation runs in the phase `"baseline"` (any word but "train" is a pause, `Session.set_phase`), so its loader time is not step 0's `data_wait`; its `on_evaluate` ends it. `on_step_begin` resets an "eval" or baseline phase to "train". With more datasets to follow, the next runs in the pause this one ran in.

## Consequences

Evaluation and checkpoint stretches are pauses, not training time, and no step's loss lands on another step. The pause start depends on the flow callback running before this one (tests/test_phases.py sets the flow flags).

## Where

- sdk/src/tensorquill/huggingface.py
