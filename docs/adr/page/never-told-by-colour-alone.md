# A class, and the heatmap, are never told by colour alone

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Incident classes have colours (crimson, amber, indigo and the like), and the router heatmap is a colour scale. Readers with colour blindness, and screen readers, cannot rely on colour.

## Decision

Each class also has a shape (server/ui/js/dom.js shape()): invariant a filled square, anomaly a filled triangle, observation a filled circle, checked and clear a check drawn as a path, not checked a hatched square. The heatmap (server/ui/js/heatmap.js) only reads and draws: every colour, word and position comes from logic.js (heatmapCell, heatmapColour, heatmapGeometry, heatmapSummary and the rest). Its text summary, its legend and the line under the pointer are text, so it is never told by colour alone and a screen reader reads the same facts. It is drawn on a canvas below the ribbon and on its x extent: one row an expert, or with more experts than rows a band of them beside rows of the experts the report names, expert 1 at the top, one column a run of steps.

## Consequences

A new mark or class must get a shape and words as well as a colour. server/README.md states the shapes.

## Where

- server/ui/app.css
- server/ui/js/dom.js
- server/ui/js/heatmap.js
