# The folder of a load_state() is the one Accelerate hands its load-state pre-hook

Status: accepted. Dec 10, 2026.

## Context

With automatic checkpoint naming, `Accelerator.load_state()` given no folder loads the newest `checkpoint_<n>` under `<project_dir>/checkpoints`, sorting by the last number in each name. Accelerate does not keep the folder it picked on the Accelerator after the load, and has no public helper that names it. A folder given as `~/...` is expanded by Accelerate before it reads it. The watch used to record only the argument, so a load with no folder recorded no checkpoint manifest, and `resume_incomplete` and the tensor comparison never ran for it.

## Decision

`_load_state` registers a load-state pre-hook for the call (`register_load_state_pre_hook`, public in Accelerate 1.0.0 and 1.16.0, which call every such hook with the models and the folder they resolved) and removes it once the call returns or raises. The folder the hook was handed is recorded; where the hook cannot be registered, or the load ends before Accelerate calls it, the folder passed is recorded, as before. No second copy of Accelerate's naming rule is kept.

## Consequences

A resume through `load_state()` records the newest automatically named checkpoint, the one Accelerate loaded, and a later change of Accelerate's rule is followed without a change here. A user's own pre-hooks run before the watch's, as Accelerate runs them in the order they were registered; the watch's hook only reads its argument. tests/test_accelerator.py holds it with a real Accelerator on CPU.

## Where

- sdk/src/tensorquill/accelerator.py
