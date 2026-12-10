# The incident chart is drawn again when the theme changes, because its colours are read at draw time

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

chart.js reads the chart's colours from the document's CSS properties (getComputedStyle) when the chart is drawn.

## Decision

The incident view's mount holds one listener on the window's "tensorquill-theme" event, which calls kept.redraw (drawing the chart, or the heatmap when no series exists, at the current zoom). The listener is removed when the route changes.

## Consequences

Without the redraw a theme change would leave the chart in the old theme's colours.

## Where

- server/ui/js/views/incident.js
