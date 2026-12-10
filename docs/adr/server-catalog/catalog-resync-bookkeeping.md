# How the catalog counts dropped offers for resync, and why the store-ID event never needs one

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

When an offer to the catalog is lost, the run is listed as stale with a drop number; a resync clears drops numbered at or below what it read after. The catalog file is named by the store's ID and opened for it; `CatalogEvent::StoreId` (store.json) is the only event with no run ID.

## Decision

The number is taken before the lock, so a drop numbered later may take the lock first: the entry keeps the maximum number, and a resync that read before any of them clears none. Applying a StoreId event does nothing, and losing one marks no run stale: there is nothing to resync.

## Consequences

A resync never clears a drop it did not read after. store.json writes cannot make the catalog behind.

## Where

- server/src/catalog/events.rs
- server/src/catalog/writer.rs
