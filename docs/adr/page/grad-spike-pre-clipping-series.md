# A total gradient spike charts the pre-clipping norm, chosen from the step's row before the chart is drawn

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The report calls both totals grad_norm. grad_norm is read after clipping and can stay flat while the pre-clipping norm (clip_grad_norm) is the spike.

## Decision

For a grad_spike whose first series is grad_norm, the view first reads the row at the incident's step with columns scalars,clip_grad_norm (the same read that fills the scalars at the step), then calls seriesFor again with that row, which picks the pre-clipping series; only then is the chart drawn.

## Consequences

Held by views.test.mjs "a total gradient spike charts the norm that spiked".

## Where

- server/ui/js/views/incident.js
