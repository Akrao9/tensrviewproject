# What a heatmap row and cell show: experts in rows or bands, each cell the step farthest from an even share, the incident marked outside the cells

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A router can have hundreds of experts and a column spans several steps. An average would hide one starved or dominant step, and a mark drawn over cells would hide data.

## Decision

heatmapRows lays the rows top to bottom in at most `tallest` CSS pixels: one row an expert while each is at least HEATMAP_ROW_PIXELS (2) screen pixels tall and, when the report names experts, LEGIBLE_ROW (6) CSS pixels. Otherwise each featured expert (the first HEATMAP_FEATURED, 8, in the report's order) has a row of its own FEATURED_ROW (12) tall, and every other expert is in a band of up to `band` experts in order, each band at least 2 screen pixels; a row's `holds` counts the named experts in it without a row of their own, marked at the left. A column holds each expert's lowest and highest share of one step's tokens, and a band keeps its experts' lowest and highest; the cell shows the one farther from an even share (1 / experts) on a log scale, so one starved or dominant step of a wide column is not averaged away; a share of 0 is the farthest of all. `value` is that distance from -1 (8 times less or none) to 1 (8 times more). Where the lowest is at most half an even share and the highest at least twice one, both are drawn (split: the upper half fewer, the lower half more). A column with no step of the router is "absent", one whose steps routed no token "idle". A nonzero share is never written as 0% ("under 0.1%" below 0.1%). The incident's steps are a bracket from its first step to the end of its last, above the rows and below them (2 pixels thick), never over a cell, with the firing step's tip above.

## Consequences

server/README.md states the banding thresholds (about 180 experts, 360 at two pixels a point), the split cells and the brackets.

## Where

- server/ui/js/heatmap.js
- server/ui/js/logic/heatmap-layout.js
- server/ui/js/logic/heatmap.js
