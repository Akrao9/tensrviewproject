# activation_drift is "untested" although dense_outlier_check.py records it beside the spike

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

sdk/examples/dense_outlier_check.py plants an activation outlier and asserts the activation_spike incident; the run also records activation_drift beside the spike.

## Decision

The activation_drift row of kind_support._ROWS is "untested", because that script records the kind but does not check it (does not assert its incident). This follows the module rule that a script which saw a kind fire without asserting it is not counted.

## Consequences

A reader who sees activation_drift in the dense outlier run must not raise its row to "gpu" until a check asserts it.

## Where

- sdk/src/tensorquill/kind_support.py
