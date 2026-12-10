# The listing reads a rank's records as compare and the other readers read them

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The runs listing reads only parts of each records file, but what it says of ranks, attempts and refusals must agree with `compare` and the readers that read every record.

## Decision

A record whose attempt is not a number or a string (it cannot be hashed) is passed over in the tail, in the scan and in a rank read across files: no reader orders it, and `compare` cannot read it either. A whole last line with no newline is read by `compare` and refused there when it is not valid, so the listing checks its identity too (`suspect`); a last line still being written is not JSON and is left out by both. A file named for a rank whose every line was read and which holds other ranks too has its count settled by the ranks its lines name, its evidence file is still one rank's of several (`several`, `shared`), and its own rank is counted though no line names it, as `compare` counts it (unknown there).

## Consequences

The listing's ranks and refusals match what `compare` reports for the same files.

## Where

- sdk/src/tensorquill/runs_ranks.py
- sdk/src/tensorquill/runs_scan.py
