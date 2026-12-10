# ranks_unknown lists at most 1,000 ranks, as the server does

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The server's `LISTED_RANKS` in watchdog.rs (wave AR, lane AR-4) was matched here by lane AS-1 of wave AS.

## Decision

`LISTED_RANKS = 1_000`: the `ranks_unknown` reason lists the lowest; `ranks_omitted`, written only when some are left out, counts the others; `detail` gives the whole count.

## Consequences

Both sides are held to sdk/tests/fixtures/ranks_unknown/cases.json.

## Where

- sdk/src/tensorquill/evidence_status.py
