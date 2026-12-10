# Modules the capture cannot read are named once for the run under layers_not_read; coverage decides whether the activation kinds stay checked

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The capture says which modules' outputs it cannot read at all (`layers_not_read`, module to why). Rule source: DETECTOR_RULES_CONTRACT.md part 7.

## Decision

The `layers` entry of `not_checked` names those modules once for the run. When some records carried layer statistics (`coverage` "partial"), the activation kinds (`activation_spike`, `activation_drift`, `dead_activations`, `LAYERS_NOT_READ_KINDS`) stay `checked` for the modules read and name the others under `modules_not_judged`; when no record carried any ("none") they are `unavailable`.

## Consequences

A module read on some records and not on others is not named: v1 does not represent an intermittent gap, and such a module is judged on the records that hold it.

## Where

- sdk/src/tensorquill/evidence_activations.py
