# A cross-rank kind with one rank observed is compared with nothing and is never said to agree

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Sources: STEP_AND_EVIDENCE_CONTRACT.md section 2 and REPLICA_OBSERVATION_CONTRACT.md section 4a.

## Decision

When one rank was observed, a cross-rank kind says `NO_PEER_WORDS` ("one rank observed, zero peers compared") and is `not_configured` without enough history. A judge result that lists one rank alone in `ranks_compared` is treated as having compared nothing.

## Consequences

No reader can report agreement between ranks when only one was seen.

## Where

- sdk/src/tensorquill/evidence_all_ranks.py
- sdk/src/tensorquill/evidence_common.py
