# A positive loss scale below 1 needs a prior higher reading to trigger loss_scale_trouble

Status: accepted. Dec 13, 2026. Amends loss-scale-rule.md.

## Context

The rule raised at the first recorded loss scale below SCALE_FLOOR (1.0) or at SCALE_SKIP_RUN (10) scaler-confirmed skips in a row. PyTorch's `GradScaler` takes any positive `init_scale`, and the audit of Dec 13, 2026 reproduced, with a CPU `GradScaler` started at 0.5, five applied updates and `loss_scale_trouble` at step 0, the run unhealthy; started at 1.0 the run was healthy. A low scale that the run was given is the user's setting; a scale that the scaler drove down from a higher one is the overflow trouble the rule is for.

## Decision

Amended Dec 14, 2026. A finite scale of zero or less raises immediately, including the first reading. A positive `init_scale` of `1e-50` rounded to zero in a CPU run and produced NaN weights on the first update. The scale reading alone must suffice when gradient and layer capture are off. A simultaneous streak of ten scaler skips retains the reason `skips`.

A positive scale below SCALE_FLOOR raises (reason `scale`) only when it is below a higher scale recorded before it in the records fed to the rule, across attempts: a resume whose first scale is below 1 after an earlier attempt recorded a higher one raises, and so does a fall while already below 1 (0.5 to 0.25). A positive scale below 1 that never fell, constant or rising from the first one recorded, raises nothing. The highest scale is kept as running state in `_LossScale`, read where the scale was read before (records with `step_skipped`), so records fed in pieces give what all of them give at once. The skip streak, the counts, caller skips and partial steps are unchanged, and no kind or class was added. The low scale is not said by a new mechanism: it is in the `grad_scale` series the readers already give (the MCP server's run-level series, the Rerun export's "Loss scale").

## Consequences

Reproduced after the change: a scaler started at 0.5 with every update applied raises nothing and the run reads healthy; a scaler started at 65536 and halved by seventeen overflows, never two in a row, raises at the first record whose scale is below 1, reason `scale`; ten real scaler skips in a row raise with reason `skips`; a fall to 0.5 followed by a recovery to 4.0 keeps the incident at the fall. Two shared cases that recorded a single low scale (behaviour's `a_low_loss_scale_on_a_skip_only_the_caller_reported`, wave_ae's `a_low_loss_scale_on_a_partial_step`) now record a higher scale first; their expected results are unchanged. wave_ae's generator cannot run at the base commit (a case it calls new is built), so its `cases.json` was edited for that case exactly as the generator now writes it. A first positive reading already below 1 in a run whose earlier records are not fed (a judge started mid-run) reads as a setting.

## Where

- sdk/src/tensorquill/evidence_steps.py
- sdk/tests/test_loss_scale_low_start.py
- sdk/tests/fixtures/behaviour/make_cases.py
- sdk/tests/fixtures/wave_ae/make_cases.py
