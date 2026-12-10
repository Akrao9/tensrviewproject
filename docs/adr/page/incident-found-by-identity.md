# An incident page finds its incident by identity, never by its place in the list

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The incident view's address carries the incident's key (incidentKeys). A run's reports can change after the address was made.

## Decision

The view looks the incident up by its key (logic.findIncident). When no incident has it now, the page says "No incident of this run has this identity now.", links to the run's incidents, and shows no other incident in its place.

An address made before Dec 10, 2026, when keys had no part after `~`, opens the incident whose key without that part is the address only when exactly one incident has it now; when several have it, it opens none of them. One case of that is not told apart: an old address of the first of several such incidents, after that incident has left and one other with the same old key remains, opens the one that remains; nothing stored tells the page which of them the address was made for. An address that ends in the old list-order counter (`~2`, `~3`) opens no incident: the counter named a place in the list, not an incident, so the page cannot tell which one it meant.

## Consequences

Held by logic.test.mjs (findIncident: "found where it moved to", "gone: not another incident", and "an address made before incidents carried their own identity opens only what it named unambiguously").

## Where

- server/ui/js/views/incident.js
