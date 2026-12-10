# Every reader shows a score and a router's assignments in the same words

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

DETECTOR_RULES_CONTRACT.md part 1 (scores) and part 7 (routing source).

## Decision

A reader shows a score as the number to one decimal place, or why there is none (SCORE_WORDS: short_history, no_dispersion). A null score is never shown as 0, and the line is never left out. A router's assignments are named by where they were taken (ROUTING_WORDS): "dispatched" only when the capture says `point` is "dispatched".

## Consequences

A reader that showed a null score as 0, dropped the line, or called requested assignments dispatched would read healthier or more certain than the data.

## Where

- sdk/src/tensorquill/mcp_render.py
