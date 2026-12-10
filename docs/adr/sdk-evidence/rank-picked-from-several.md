# When rank= picks one rank, the evidence names it and, for a file or list, lists every rank the source held

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A reader such as `mcp_server` may hold records of several ranks beside one evidence file (lane U7, Nov 19, 2026). A file or list may hold several ranks; a store's rank folder holds one (L21).

## Decision

The evidence carries `rank`, the rank judged, and a reader uses its samples only for that rank. With `rank` given, a file or list is read whole so that the ranks it holds are kept, and `ranks_in_source` lists them when the source held ranks other than the one judged: the evidence is that one rank's and the others are not judged in it. A store's rank folder is not read whole for it.

## Consequences

An evidence file beside a file of several ranks says it is one rank's.

## Where

- sdk/src/tensorquill/evidence_rank.py
