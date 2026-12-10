# The heatmap's colour scale: blue to grey to orange in OKLab, clipped at 8 times, with empty cells hatched or dotted

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Each heatmap cell has a share of tokens relative to an even share. Some readers have red-green colour blindness; the page has light and dark themes.

## Decision

A cell's colour runs from an even share (the neutral middle) to 8 times less or more on a log scale (HEATMAP_CLIP = 3, the clip in powers of two); past that it keeps the end colour, in HEATMAP_STEPS (6) steps each way. Colours are mixed in OKLab (converted from sRGB hex), as the eye sees them. The scale is diverging: blue for fewer tokens than an even share, orange for more, a neutral grey between; blue and orange stay apart for readers with red-green colour blindness. Each theme has its own ends, darker on the light ground and lighter on the dark one (HEATMAP_SCALE). A cell with no share is drawn so that neither kind reads as a colour of the scale: a column that routed no token hatched, one with no counts stored dotted (HEATMAP_EMPTY).

## Consequences

server/README.md states blue fewer, orange more, grey even, own ends in each theme.

## Where

- server/ui/js/logic/heatmap-colour.js
- server/ui/js/logic/heatmap.js
