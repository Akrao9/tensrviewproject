# The heatmap is painted on whole screen pixels, and the pointer reads the same edges the paint used

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The heatmap is a canvas at the screen's pixel ratio. Rows and columns have fractional CSS sizes; adjacent cells drawn at fractional edges leave seams; float sums can fall a last digit short. A mouse event's offsetX and offsetY are rounded to whole CSS pixels, while a pointer event's clientX keeps fractions: at 2 screen pixels a CSS pixel a row's edge can lie at 100.5, which offsetX reports as 100 or 101. A canvas box can begin part way into a screen pixel (40.39 CSS pixels down is 80.78 screen pixels at 2), and Chrome paints the canvas from the nearest whole one (81), as it did at screen ratios 1, 1.5, 2 and 3 in headless Chrome on Dec 4, 2026; Chrome's device emulation, which scales a page laid out at ratio 1, began the canvas at the nearest whole CSS pixel instead (80 there). On touch, pointerleave fires as the finger lifts.

## Decision

heatmapPaintRows and heatmapPaintColumns put every edge on whole screen pixels (a column at least one screen pixel wide), so there is no seam and no row painted over another, and the pointer (heatmapCellAt) reads those same edges in whole screen pixels, with 1e-6 slack so a place computed as an edge less a box's top does not fall short. canvasPoint takes the middle of the screen pixel the pointer is on, counted from the screen pixel the canvas begins on; the box's size and the drawn size differ only where the holder's width is not a whole CSS pixel. Band heights are floored to 1e-6 so the rows' sum never passes the height. Labels exactly `gap` apart are both kept (LABEL_SLACK 1e-6): two adjacent 12-pixel rows can be 11.999999999 apart (512 experts at a ratio of 1.5 or more). The geometry is computed before the early return for a missing canvas context, so the label, the legend and the summary still say the rows. A touch reads the cell it lands on and that text stays after the finger lifts (pointerleave clears it only for a non-touch pointer).

## Consequences

Using offsetX, dropping the snap or the 1e-6 slacks, or clearing the hover on every pointerleave would bring back off-by-one cells, seams, dropped labels or a touch read that vanishes at once.

## Where

- server/ui/js/heatmap.js
- server/ui/js/logic/heatmap-layout.js
