# Observation settings mappings are pooled by their JSON text and compared by identity

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Every observation carries a settings mapping, and most carry the same one.

## Decision

Each distinct mapping is kept once in `_SETTINGS_POOL`, keyed by its JSON text with keys sorted, capped at 1024 (`_SETTINGS_POOL_CAP`); past the cap a mapping is copied as any value is. Every observation with the same settings holds the same object, so comparing a step's ranks is a test of identity and no observation's settings are copied again. The last 8 pooled mappings are checked first (`_SETTINGS_LAST`), since most observations carry one of them. The ids in `_SETTINGS_POOLED` are safe keys because pooled mappings live as long as the pool. The answer for the same ranks holding the same pooled mappings is made once and kept (`_SETTINGS_COMPARED`, only read); a mapping not pooled is compared each time.

## Consequences

Memory and time grow with distinct settings, not with observations.

## Where

- sdk/src/tensorquill/evidence_replica.py
