# A store run of several ranks takes its kinds checked from the all-ranks rule

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The all-ranks view carries `kind_checks` for the whole run (`evidence_all_ranks.run_kind_checks`).

## Decision

For a store run of more than one rank, `_store_row` fills the run state, incidents and kinds checked from the view through `_all_ranks_cells`: a kind is checked only when every judged rank checked it.

## Consequences

"Nothing found" for a checked kind is said of every judged rank, never of some.

## Where

- sdk/src/tensorquill/runs_rows.py
