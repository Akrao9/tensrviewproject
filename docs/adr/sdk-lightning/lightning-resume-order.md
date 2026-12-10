# A resumed Lightning fit takes its start step and loaded manifest from on_load_checkpoint, which runs before on_fit_start

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lightning calls on_load_checkpoint before on_fit_start, where the session begins, and restores the loops' progress only after on_fit_start, so trainer.global_step still reads 0 there on a resumed fit. The checkpoint loader's entry follows CHECKPOINT_TENSOR_CONTRACT.md (provenance).

## Decision

on_load_checkpoint builds the loaded manifest and keeps it (with the checkpoint's global_step) until on_fit_start. It is compared there with the module `init` is given, since Lightning loads the checkpoint's `state_dict` into that module, so that state_dict is the loader's entry. start_step defaults to max(trainer.global_step, the loaded step).

## Consequences

Without it a resumed fit would number its steps from 0 again.

## Where

- sdk/src/tensorquill/lightning.py
