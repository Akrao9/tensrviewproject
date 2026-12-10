# A lone records file is shared by its ends or the world size, never by which rank wrote its last line

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`shared` marks a lone file read as one run of several ranks.

## Decision

`shared` is set for a lone file that holds several ranks by its ends, or whose count is unsettled with a world size above 1; a file read on every line that holds several ranks is shared with its count settled (AA5). It is not decided by which rank wrote the last line alone.

## Consequences

Which rank wrote the last line changes from one listing to the next; deciding on it would make the row flip between listings.

## Where

- sdk/src/tensorquill/runs_ranks.py
