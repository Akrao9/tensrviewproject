# The step a session starts at is never inferred; init warns once when it numbers from 0 over a run's records

Status: accepted. Dec 13, 2026.

## Context

On Dec 13, 2026 a nanochat job was killed at step 745 and started again from its step-500 checkpoint under the same
run ID and with no `start_step=`. Its new attempt was numbered from 0 again, and only the reader said so afterwards
("749 steps recorded more than once; pass start_step= to tensorquill.init when resuming"), when the job could no
longer be started right.

TensorQuill could take the first step from the records already written, or from a checkpoint. Neither is right in
general:

- A job may resume on purpose from a checkpoint older than the last record (the nanochat job resumed at 500 with
  records through 749), so the last recorded step plus one is the wrong number for it.
- A records file under a reused run ID may belong to an earlier, unrelated run: going on from its last step would
  number a new run as a continuation.
- Frameworks count steps differently (optimizer steps, micro-batches, iterations from 1, steps that a loss scaler
  skipped), and a checkpoint's own counter (`global_step`, `iteration`, `step`) means what its framework means.
  A step read from one would have to be translated, and a wrong translation repeats or skips step numbers silently.

## Decision

`start_step=` stays the only way to set the first step (the framework callbacks pass their trainer's global step
through it). Nothing is inferred.

At the start, when the session would number its first step 0 and the rank's records file already holds training
steps of this run ID, one warning says so, with the last step written there, and says what to do in each of the two
cases it cannot tell apart: a resume (pass the next optimizer step as `start_step=`) and a new run (use a new run
ID). It is evaluated where the first step's number becomes final: at `init` with automatic steps, whose numbering
only `start_step` sets, and at the first `session.step()` or `session.record_step()` with `auto_step=False`, whose `step=` may
number it, and then only when that step is 0. The Hugging Face `Trainer` restores its state before `on_train_begin`, and
Lightning restores its callbacks before `on_fit_start` under the default strategy, so a resume through either
callback passes a step above 0 and is not warned of.

It reads only the last 1 MiB of a plain `JsonlSink`'s file (a 3,000-step file of full capture was 20 MB), once, on
the thread that calls `init`, and only on rank 0, as the start line is said: every rank is given the same
`start_step`. Where it cannot know cheaply and for certain (a gzip file, a sink of the caller's own, a second
writer's file, a last 1 MiB with no training step of this run and rank), it says nothing rather than guess. It never
raises, and under `python -W error` it is logged instead, as capture's other warnings are.

## Consequences

- A resume without `start_step=` is said at the moment it can still be stopped and started right; the records it
  writes, the attempts and the reader's `repeated_steps` are unchanged.
- A new run under a reused run ID is warned of too, which is true: its steps repeat the earlier run's.
- The number given is the last step written, which is not the highest when an earlier start already numbered from 0
  again.
- Since Dec 14, 2026, Lightning strategies that restore after setup start capture at `on_train_start`.
  This lets the callback use the restored step and manifest. See [Lightning resume order](../sdk-lightning/lightning-resume-order.md).

## Where

- sdk/src/tensorquill/capture_files.py (`_numbering_found`, `_last_training_step`, `_numbering_restarts`)
- sdk/src/tensorquill/capture.py (`init`, `Session._say_numbering`, `Session.step`, `Session.record_step`)
- sdk/tests/test_resume_numbering_warning.py
