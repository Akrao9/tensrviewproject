# An incident page finds its incident by identity, never by its place in the list

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The incident view's address carries the incident's key (incidentKeys). A run's reports can change after the address was made.

## Decision

The view looks the incident up by its key (logic.findIncident). When no incident has it now, the page says "No incident of this run has this identity now.", links to the run's incidents, and shows no other incident in its place.

## Consequences

Held by logic.test.mjs (findIncident: "found where it moved to", "gone: not another incident").

## Where

- server/ui/js/views/incident.js
