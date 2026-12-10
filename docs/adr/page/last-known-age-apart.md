# A last-known age is kept apart from its text so the shell updates it each second without rebuilding the view or re-announcing it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A view drawn after its latest read failed says "Last known, read N s ago"; the age moves every second. A caption that is an aria-live region is announced again whenever its text changes.

## Decision

freshness.js gives the age words ("read 15 s ago", lastKnownAge) apart from the text, and the shell rewrites them each second inside the elements that hold them, never rebuilding the view (main.js ticks the shell every 1000 ms). captionLastKnown gives the caption "Last known: ..." with no age, and the age apart, for an element outside the live region, so the caption is not announced again as the age moves.

## Consequences

Putting the age back into the caption would make a screen reader announce it every second.

## Where

- server/ui/js/logic/freshness.js
