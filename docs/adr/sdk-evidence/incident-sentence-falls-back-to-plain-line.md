# An incident whose sentence cannot be built is listed with the plain line, never raised

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A stored incident lacking a key its sentence reads (a report made elsewhere) ended the watcher and the summaries with KeyError until Dec 6, 2026 (sdk/tests/test_read_server_report.py::test_an_incident_lacking_a_key_is_listed_and_ends_no_reader).

## Decision

`incident_line` catches any exception from `_describe` and writes "Incident at step <step>: <kind>" instead, as `judge.incident_sentence` already did.

## Consequences

A malformed incident costs its sentence, not the reader.

## Where

- sdk/src/tensorquill/evidence_summary.py
