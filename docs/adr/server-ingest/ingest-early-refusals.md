# Ingest refuses bad identities and unstorable columns before anything is placed or kept

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The run ID becomes a directory name in the store. The watchdog walks every rank a world size names. Parquet cannot write a union (`parquet` 60.2.0 panics at `arrow/schema/mod.rs:967`): the first flush of it would panic the timed flusher's task for good (AUDIT.md A-8, Dec 6, 2026). No reader reads protocol 4's `layers_json` and `moe_stats_json` since Dec 6, 2026 (the judge and the read API read protocol 5's typed `layers` and `moe_stats`). Provenance: AUDIT.md B-6 (Dec 6, 2026), lane AR-4.

## Decision

The rank is read as an `i64`, so a rank over the limit that no `i32` holds is refused with the limit's words. A run ID `possible_run_id` refuses is refused with its reason; on a local-disk store one longer than a folder's name would otherwise fail at the write as UNAVAILABLE, which reads as an outage. A negative `sender_attempt` is refused as a negative `attempt` in a row is (`split_by_attempt`), before it is placed. A world size over the limit is refused before anything of the batch is placed, counted or kept. A union column is refused before any row is kept; a union as a dictionary's values never gets here (a dictionary batch ends its stream in `Decoder::decode`), and a union inside a struct, list or map is refused under its top-level column's name, found through a schema of that column alone (`Schema::flattened_fields`). The JSON-text columns are refused the same way, since a part of them would be judged without its layers and MoE statistics and nothing would say so.

## Consequences

Senders get INVALID_ARGUMENT with a reason instead of an outage; the flusher never panics on a column type; no part is stored that readers would misjudge.

## Where

- server/src/ingest.rs
