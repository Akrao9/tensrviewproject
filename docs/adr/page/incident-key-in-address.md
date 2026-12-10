# An incident's address key follows the SDK's incident identity, and a liveness incident is keyed by how it stopped

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The incident view has an address (#/runs/<id>/incidents/<key>) that must stay valid while the run's reports change. A stalled run's liveness incident moves its step on each read.

## Decision

incidentKey builds the key from where it was raised (its rank, or "run" for the run's own incidents), its kind and what names it, after the SDK's compare.incident_identity (sdk/src/tensorquill/compare.py): the first step and everything the record names (parameters, modules with the statistic read, routers, each expert as router#expert, layers, blocks, a layer number, a reason, an epoch). For the run's liveness incidents (job_stalled, rank_silent) it uses how it stopped (`assessment`), not the step, which moves while the run stays stalled.

## Consequences

A change to compare.incident_identity should be carried here too. Duplicate keys are told apart by a list-order counter; see the issue incident-duplicate-key-counter-unstable.

## Where

- server/ui/js/logic/incidents.js
