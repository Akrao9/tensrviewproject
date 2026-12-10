# An incident's address key follows the SDK's incident identity, and a liveness incident is keyed by how it stopped

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The incident view has an address (#/runs/<id>/incidents/<key>) that must stay valid while the run's reports change. A stalled run's liveness incident moves its step on each read.

## Decision

incidentKey builds the key from where it was raised (its rank, or "run" for the run's own incidents), its kind and what names it, after the SDK's compare.incident_identity (sdk/src/tensorquill/compare.py): the first step and everything the record names (parameters, modules with the statistic read, routers, each expert as router#expert, layers, blocks, a layer number, a reason, an epoch). For the run's liveness incidents (job_stalled, rank_silent) it uses how it stopped (`assessment`), not the step, which moves while the run stays stalled.

Since Dec 10, 2026 the key also carries, after a `~`, what tells apart the run's own incidents that name the same things at the same step, read from the incident alone: its `collective`, `launch` and `source`, its `group` (the ranks of a replica group, or a process group's id, desc and size) and the display names of its `violations`, the fields compare.incident_identity and evidence._incident_identity name for these kinds. Readings of the moment (times, seconds since progress, the ranks a stall lists) are never part of a key. An incident with none of these fields keeps the key it had before. The key is a function of the incident alone, so an incident keeps its address when another with the same names arrives before it in the list or leaves. Two incidents equal in every one of these fields get one key, and the address opens the first of them; they are the same incident by the SDK's identity.

The list-order counter (`~2`, `~3`) given to duplicates before Dec 10, 2026 is gone: it moved to another incident when an earlier duplicate arrived. How an address made before that date is opened is in incident-found-by-identity.md.

## Consequences

A change to compare.incident_identity should be carried here too. Held by logic.test.mjs: "the same incident keeps its address when an earlier duplicate arrives or leaves". The rank incidents the read API lists are one a rank and kind (the catalog keeps the first of a report's entries for each), so keys collide only among the status's incidents, all keyed "run".

## Where

- server/ui/js/logic/incidents.js
