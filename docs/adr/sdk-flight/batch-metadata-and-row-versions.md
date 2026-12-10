# Batch metadata is version 3 (the upload proof) and the row's own schema_version stays 2

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Two version numbers are kept apart (WAVE_AL_CONTRACT.md section 3; D6, D7, Q1 a). The batch metadata (`app_metadata`) was 2 for protocol 5's layout; since Dec 4, 2026 (the upload proof, the wave-1 contract of that day, points 1 to 4) it is 3.

## Decision

SCHEMA_VERSION = 3 is the batch metadata's version: each row carries its record's hash and place (PROOF_COLUMNS, sent_schema) and each batch its file's `source_id` and the units it does not send (`skipped`). A server that reads only 1 and 2 refuses the stream with INVALID_ARGUMENT and acknowledges nothing, which the sender says once (`OlderServer`); this sender sends it no older version, since a sender that needs the proof does not send to a server that cannot give it. ROW_VERSION = 2 is a row's `schema_version` column, and the record's own version travels beside it in `record_version`. The row version stays 2 because the proof's columns are transport columns. Readers tell a layout by its columns.

## Consequences

History: version 2 was protocol 5's layout, and a server that read only 1 refused it the same way.

## Where

- sdk/src/tensorquill/flight_rows.py
