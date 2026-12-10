# The per-rank replica observation uses no collective and no store; its fold64-v1 signature uses SplitMix64 constants

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The replica observation contract, section 1 (REPLICA_OBSERVATION_CONTRACT.md, kept in planning/contracts). sdk/README.md (the automatic drift check) describes the record.

## Decision

Each rank records its own observation of its replicated parameters with no collective and no store: the fingerprints (`name-v1` projection) and an exact signature (`fold64-v1`), compared later by a reader that has every rank's record. Nothing here talks to another rank. `fold64-v1`'s constants are the golden-ratio increment `0x9E3779B97F4A7C15` and the two multipliers of SplitMix64's finaliser (Steele, Lea and Flood, 2014), `0xBF58476D1CE4E5B9` and `0x94D049BB133111EB`, held as signed int64 so torch can hold them.

## Consequences

A training step never waits on another rank for the drift check. The constants are part of the signature's definition: changing one changes every signature.

## Where

- sdk/src/tensorquill/distributed.py
