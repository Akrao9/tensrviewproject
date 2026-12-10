# An unread gradient makes only grad_spike unavailable; each kind's input decides

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

STEP_AND_EVIDENCE_CONTRACT.md section 2, which replaces lane Z2's call that made all three kinds `unavailable`.

## Decision

`grad_spike` is judged from the total gradient norm, which leaves the unread parameter out, so it is `unavailable`. `non_finite` (layer statistics and each norm that was read) stays `checked`. `stalled_weights` (each parameter's own history) is `checked` for the parameters read and names the unread ones under `parameters_not_judged`.

## Consequences

Only the kind whose verdict the missing gradient can change is marked unavailable.

## Where

- sdk/src/tensorquill/evidence_gradients.py
