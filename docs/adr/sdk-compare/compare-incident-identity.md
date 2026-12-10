# The run's own incident kinds are named by what names the fault, without each run's ranks, launch or group

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The all-ranks view never groups the run's own kinds across ranks (from the server's status, the checks across ranks, and the sources read beside the records), so `evidence._incident_identity` does not know them. The `incident_identity` docstring states the identity of each kind.

## Decision

`RUN_LEVEL_KINDS` take their identity from `_run_level_parts`. A hang is suspected from the status alone and confirmed when Flight Recorder dumps given beside it show a stuck collective: both are the same stall (`_HANG_ASSESSMENTS`), whether or not dumps were given. `replica_activation_mismatch` is named by the blocks whose outputs differ, in the model's order; the launch and group of ranks are each run's own. `duplicate_batches` and `memory_imbalance` are named by the kind alone: the ranks are each run's own, in `where`.

## Consequences

Two runs meeting the same fault on other ranks or launches show one entry, with each run's ranks in `where`.

## Where

- sdk/src/tensorquill/compare.py
