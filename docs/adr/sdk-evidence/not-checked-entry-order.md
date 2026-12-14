# The order of not_checked entries: clip_groups after update_size and before gradients; unread stored columns last

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`RankJudge._ruled` builds the rank's `not_checked` list. The `clip_groups` entry is the other entry of `update_spike`. The order was first set to match the server's report (WAVE_AE_CONTRACT.md, `clip_groups_beside_other_entries`), when the server had detectors of its own.

## Decision

`clip_groups` goes right after `update_size` and before `gradients`, and `zero_lr` (since Dec 13, 2026) right after `clip_groups`. The entries for stored columns that could not be read (`flight.ColumnsNotRead`) go last, so that a kind another entry names keeps that entry's reason.

## Consequences

The `clip_groups` position is held by the shared case `clip_groups_beside_other_entries` in sdk/tests/fixtures/wave_ae/cases.json. History: "where the server puts it" no longer holds, since the Rust detectors were retired on Nov 30, 2026 and server/src has no `clip_groups`.

## Where

- sdk/src/tensorquill/evidence_rank.py
