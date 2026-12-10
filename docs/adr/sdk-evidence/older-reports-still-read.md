# Reports and statuses written by older versions are still read: missing class, missing incidents list, the attention "too few probes" entry

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Evidence files, server reports and statuses written before a key existed are still read by this version.

## Decision

Classes are stamped from this version's table (`with_classes`) before incidents are grouped, so a report written without `class` groups the same. A status from a server that did not yet write its `incidents` list is read through `detect_watchdog_incidents`. `_CHECK_KINDS` keeps the `attention` entry ("too few probes"), which is no longer written, because evidence and server reports made before `enough_history` carry it.

## Consequences

Removing any of these fallbacks would change how older reports read.

## Where

- sdk/src/tensorquill/evidence_all_ranks.py
- sdk/src/tensorquill/evidence_kinds.py
