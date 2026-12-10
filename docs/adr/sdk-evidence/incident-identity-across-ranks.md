# Activation incidents are compared across ranks with their modules in the model's order, not sorted

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`_incident_identity` decides when two ranks' incidents are the same; for most kinds it sorts the names it compares.

## Decision

For the activation kinds the modules are kept in the order the incident lists them (the model's order), because the first block named is where the fault started.

## Consequences

Sorting them would make two incidents that started in different blocks read as the same.

## Where

- sdk/src/tensorquill/evidence_all_ranks.py
