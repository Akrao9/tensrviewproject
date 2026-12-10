# The catalog keeps what the store's latest documents say: a status's ranks replace the run's, and one incident row a kind

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The store holds only the latest status of a run, and a rank report lists incidents in order.

## Decision

Writing a status deletes the run's ranks before inserting the status's ranks, so a rank a later status no longer lists is not kept from an earlier one. Incidents are inserted with INSERT OR IGNORE so there is one row a kind: the first of the report's entries for it, in the report's order.

## Consequences

The catalog never shows a rank or an incident entry the store's latest documents do not.

## Where

- server/src/catalog/writer.rs
