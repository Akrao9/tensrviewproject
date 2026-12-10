# Which series shows an incident: the pre-clipping gradient total when recorded, and a rule only in the series' own unit

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

grad_norm is read after gradient clipping, so it can stay flat while the pre-clipping norm is the spike the report names. routing_entropy_collapse's baseline is a share of the largest entropy, not an entropy.

## Decision

The whole-model gradient spike is judged on the pre-clipping total (clip_grad_norm) once the run records one, and on grad_norm otherwise; the chart follows: with that step's record (stepRow) it names clip_grad_norm when present; without one, the post-clipping series is named and the view reads the row before it draws. A rule (baseline or threshold) is drawn only in the series' own unit: routing_entropy_collapse's baseline is drawn as the mean over ln of the number of experts when the report gives the number of experts, and not drawn otherwise.

## Consequences

Drawing grad_norm alone would show a flat line for a real spike.

## Where

- server/ui/js/logic/series.js
