# The ribbon, the chart and the heatmap share one x extent, a step taking [step, step + 1)

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The incident view draws the ribbon, then a heatmap and a chart below it; a span must line up with its curve and its cells.

## Decision

In logic/ribbon.js ribbonLayout a step takes [step, step + 1) of the width between x0 and x1, so the first step starts at x0 and the last ends at x1, and step s sits at the middle of its column. The ribbon's left edge is the gutter's width in from the content's edge and its right edge RIGHT in from the other; chart.js puts uPlot's plot on the same edges, and logic/heatmap-layout.js heatmapGeometry places each column's x from its steps on the same scale (columns outside the range left out). On the ribbon each incident is a span in its class's row (rows only for the classes present, at most three, in the order invariant, anomaly, observation; an incident of no known class shares the last row), at least minWidth wide; one of a single step is a tick; steps after `judged` are an open stretch at the right end. On the chart the incident's steps are a shaded band (unless that covers more than 90% of the run), the report's baseline or threshold a dashed rule named with its value, the firing step a mark; uPlot is vendored (window.uPlot, loaded by index.html).

## Consequences

Changing the gutter, RIGHT or the step-to-x mapping in one of the three alone breaks the alignment.

## Where

- server/ui/js/chart.js
- server/ui/js/logic/heatmap-layout.js
- server/ui/js/logic/ribbon.js
- server/ui/js/ribbon.js
