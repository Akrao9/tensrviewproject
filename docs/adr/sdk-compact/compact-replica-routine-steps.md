# Compact evidence drops routine replica step entries and does not anchor on one-rank groups

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The ranks' replica observations give `replica.steps` one entry per observed step, launch and group, for the whole run: about 208 bytes each, 200 entries at 10,000 steps observed every 50 (REPLICA_OBSERVATION_CONTRACT.md section 4, now in planning/contracts). A group of one rank is listed in `kind_checks.replica_drift.coverage.not_compared` with everything its entry says (`_replica_gap`).

## Decision

An entry is routine when it says nothing a reader needs beyond the counts: every rank of its group sent an observation (coverage complete), and either fingerprints and signatures were compared and agree, or the group is one rank, so nothing could differ (the kind's entry in `kind_checks` says so, `not_configured`, with its coverage). It has no other key: no drift, no differing signature, no parameter left out of the comparison, no gathered spread, no projection difference. Routine entries away from an anchor are left out. A one-rank `not_compared` entry is not an anchor: nothing could be compared, which is no step to look around.

## Consequences

A one-rank run's compact file carries no replica windows; any non-routine entry keeps its whole step.

## Where

- sdk/src/tensorquill/compact.py
