# How a server's report becomes evidence

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A judge's report gives each incident a `sentence` (`judge.report_from_evidence`) and `proven` (`kind_support`). The server never has the flight recorder or TrainCheck files. Lane AD1: the top-level thresholds took the report's values raw while `detection` held only those it can read, so a value that is not a detector threshold was on top and the default below.

## Decision

`sentence` and `proven` are dropped, so every reader has the incident as `build_evidence` gives it and makes its words from it (a report without them reads the same). `flight_recorder` and `traincheck` entries are dropped and checked here when asked for, as in `build_evidence`. The top-level thresholds are the same values as `detection.thresholds`. `moe_source` is passed on (rules contract, part 7; wave AD's seam), since without it a reader could not say whose assignments the counts are. A store is expected to hold the server's status. `kind_checks` takes the report's values for the kinds it judges and this reader's for the rest; a report older than the key leaves what was checked unsaid.

## Consequences

Evidence from a report reads as evidence built from records.

## Where

- sdk/src/tensorquill/evidence_status.py
