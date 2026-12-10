# Ranks above 0 write their numerical settings to a local file beside their records

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Rank 0's settings are in the run manifest (lane AR-6, item 9's option A). A second writer of a rank writes `<run_id>.rank<N>.<pid>.jsonl` (`sink.JsonlSink`); a second writer of rank 0 writes no run manifest (lane AR-7).

## Decision

Each rank above 0 writes the same block to `<run_id>.rank<N>.settings.json` beside its records at `init` (`write_rank_settings`, one line of `capture.init`). The file follows the sink's file as the end marker does: a second writer writes `<run_id>.rank<N>.<pid>.settings.json` and never replaces the first writer's; so does a second writer of rank 0. A rank started again under its run ID keeps an earlier start's settings that differ, as the manifest does (`merge_numerical_settings`). The file ends in neither `.jsonl` nor `.run.json`, so no folder scan takes it for records or a manifest.

## Consequences

The file is local only: a server's store never sees it.

## Where

- sdk/src/tensorquill/manifest.py
