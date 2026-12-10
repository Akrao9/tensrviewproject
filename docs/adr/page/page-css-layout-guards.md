# Two small layout rules of the style sheet that a tidy-up would undo

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

In the top bar the crumbs are run ID then the current page (Ranks, Incident); the run ID can be long. In the heatmap legend a label can wrap onto several lines on a narrow screen.

## Decision

The last crumb after the run's (.crumbs li:nth-child(n+3):last-child) has flex-shrink: 0, so the current page's crumb keeps its words and the run ID before it takes the ellipsis. A heatmap legend item aligns to flex-start and its swatch has margin-top calc((1lh - 14px) / 2), so the swatch stands beside its label's first line, also where the label wraps.

## Consequences

Centring the swatch (align-items: center) or letting the last crumb shrink looks equivalent on a wide screen and breaks on a narrow one or with a long run ID.

## Where

- server/ui/app.css
