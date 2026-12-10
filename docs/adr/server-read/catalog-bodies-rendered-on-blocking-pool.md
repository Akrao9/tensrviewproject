# Catalog-backed bodies are rendered in the catalog read's blocking task

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Every catalog read blocks and runs on the read API runtime's blocking pool (CatalogIndex doc).

## Decision

The page of runs and each run's body are rendered to JSON inside that same blocking task, never on an async worker.

## Consequences

Async workers are never held by rendering.

## Where

- server/src/read/catalog_index.rs
