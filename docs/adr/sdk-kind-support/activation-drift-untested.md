# activation_drift was "untested" until a check asserted it (superseded Dec 13, 2026): the dense outlier runs showed it, but no check asserted it

Status: superseded on Dec 13, 2026 (see "What replaced it" below). It was accepted, recorded Dec 10, 2026 from the comments of the files below, which were then deleted; corrected the same day.

## Context

sdk/examples/dense_outlier_check.py plants an activation outlier and checks only the activation_spike incident; it names no other kind. The evidence it builds and prints judges every kind, and sdk/README.md records that its two GPU runs that passed (the A100 run at `d987509` and the RTX PRO 6000 run at `2b56eac`) also showed drift from step 254 (`std` 46 and 47 times its early level). experiments/nanomoe saw activation_drift fire on a CPU run with no planted failure, under the rule before wave AD. No script plants a drift and exits non-zero, or prints FAIL, without its incident.

## Decision

The activation_drift row of kind_support._ROWS is "untested", with no source. This follows the module rule that a script which saw a kind fire without asserting it is not counted. The kinds' counts stay 8 gpu, 7 cpu and 21 untested of 36.

## Consequences

The drift in the dense outlier runs does not raise the row to "gpu"; a check that plants a drift and asserts its incident would.

## What replaced it

sdk/examples/seeded_kinds.py (Dec 12, 2026) is such a check: its `activation_drift` case plants a drift in the middle block's `mlp.down_proj`, exits 1 unless the incident is raised inside its window naming that module, and exits 1 if the matched control reports it. It printed PASS on an RTX PRO 6000 Blackwell at `12fe107a` (GPU_RUN_SHEET.md, "Detector validation on one GPU and on two"), so the row reads "gpu" since Dec 13, 2026, and the counts are 27 gpu, 7 cpu and 5 untested of 39. The same plant at the block's output is found but named first in a later block on CUDA, and that case fails there; the row's text says so.

## Where

- sdk/src/tensorquill/kind_support.py
