# A resume's configuration is compared with a TensorQuill sidecar of the checkpoint loaded, as an observation, and is unavailable without one

Status: accepted. Recorded Dec 12, 2026, when `resume_config_mismatch` was built (`sdk/src/tensorquill/resume_config.py`, `resume_config_checks.py`).

## Context

A resume can run with other settings than the checkpoint was saved with: another accumulation, batch, world size, precision, schedule or optimizer. PyTorch's `Optimizer.load_state_dict` restores every group's hyperparameters, so what the script asks for is not always what trains. Transformers compares a few logging and saving intervals and a batch it divides by the current number of GPUs (`compare_trainer_and_checkpoint_args`); Megatron-LM checks a fixed set of arguments against the checkpoint and prefers the saved configuration over stale arguments (`check_checkpoint_args`). The comparison must be with the checkpoint actually loaded, which after a rollback is not the newest save, and must never read a pickle or a framework file it does not own.

## Decision

- The snapshot is an allowlist (`FIELDS`) of typed fields with units, read from the live optimizer and scheduler after the load, so it is the effective configuration; a requested value that did not take effect is listed as `overridden`, not compared.
- At a save it is written, whole or not at all, to a TensorQuill-owned JSON sidecar beside or inside the checkpoint, with the save's ID, step, attempt, rank and world size. A load reads that sidecar (its own rank's, else the lowest rank's), so the comparison follows the checkpoint loaded. There is no fallback to another save's record or to a framework's own files.
- The kind is an observation: a change made on purpose looks the same, and `resume_allowed=` declares one. A load of weights only is an initialization and raises nothing.
- A load whose saved snapshot cannot be read is `not_checked` (`resume_config`), so the kind reads `unavailable`, never `checked`.
- The new kind travels in `checkpoint_json`, the column the checkpoint field already had; the protocol stays 8. A server or page of an earlier version counts the unknown kind as an incident, which is stricter, never healthier.

## Consequences

Nothing runs and no record changes without the option. Checkpoints saved without it, or by another tool, are `unavailable` at their load, not clean. The global batch is derived on each side from that side's own topology, so an accumulation change that keeps it is told from one that does not. Settings outside the list (logging and evaluation intervals, model architecture) are not compared.

## Where

- sdk/src/tensorquill/resume_config.py
- sdk/src/tensorquill/resume_config_checks.py
- sdk/src/tensorquill/capture.py
- sdk/src/tensorquill/huggingface.py
