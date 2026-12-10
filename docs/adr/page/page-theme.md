# The page has a light and a dark theme of colour tokens, each text colour at least 4.5:1, and a theme choice that survives refused storage

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The page has one style sheet, server/ui/app.css, whose colours are tokens. Text must be readable against both the ground and the surface in both themes. A browser can refuse localStorage (a private window), both when the page reads a kept theme and when it keeps one.

## Decision

Light is the default; dark follows the system's preference unless the theme button chose one, which is kept in localStorage under "tensorquill-theme" (a ?theme= query also chooses). Dark is black with neutral greys, its two blocks in the style sheet alike. Text contrast against the ground and the surface, computed with WCAG 2's relative luminance: light ink 14.7 and 16.0, ink-soft 5.7 and 6.2, crimson 6.0 and 6.5, amber 5.0 and 5.4, indigo 6.0 and 6.5, teal 4.65 and 5.1; dark ink 17.9 and 16.1, ink-soft 8.6 and 7.8, crimson 7.6 and 6.8, amber 11.2 and 10.1, indigo 8.8 and 7.9, teal 11.3 and 10.1: every one at least 4.5:1. When reading the kept theme fails, the system's preference holds; when keeping it fails, the choice is not kept but this page still shows it. Both catches are deliberate.

## Consequences

server/tests/page/style.test.mjs holds every text colour to 4.5:1 in each state, and its test "the header comment's contrast figures are the tokens' own" reads the figures from the header comment of app.css: deleting that comment will fail that test, which must be changed in the same commit (for example to hold the figures in this record or in the test itself). Both localStorage catches in main.js are held by no test.

## Where

- server/ui/app.css
- server/ui/js/main.js
