# dead_activations takes each module's baseline once, from its first ACT_WINDOW records, at its ACT_WINDOW + ACT_RECENT-th row

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Each module keeps a bounded history (a deque of ACT_WINDOW + ACT_RECENT entries). A module's history only grows, so its first ACT_WINDOW records never change once the check starts.

## Decision

`dead_activations` uses the median zero fraction of the module's first ACT_WINDOW records as its baseline. It is computed once, at the module's ACT_WINDOW + ACT_RECENT-th row, while every one of those records is still in the bounded history, and kept in `baselines`; it is not summarized again for every later record.

## Consequences

Computing it later would read a window that no longer holds the first records (the deque has dropped them); computing it on every record would repeat work whose answer cannot change.

## Where

- sdk/src/tensorquill/evidence_activations.py
