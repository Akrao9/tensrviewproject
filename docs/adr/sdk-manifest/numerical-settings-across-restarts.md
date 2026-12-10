# A run started again keeps the latest settings in place and earlier differing starts, capped

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A run resumed many times would otherwise grow its manifest without bound. The server's limit for a whole manifest is 64 KiB.

## Decision

The latest start's settings stay where a reader looks (`settings`, `read_at_utc`, and `starts`, the starts in a row that had them). An earlier start's are kept only when they differ from the start after it, as one entry of `earlier_starts`, oldest first, in the same shape; the same settings again add one to the count. Settings are the same when every entry's value, reason for not being read and cut length are (`SETTING_COMPARED`; a warning given while reading is no difference). At most `EARLIER_STARTS_MAX` (8) earlier starts, and the whole `numerical_settings` block at most `NUMERICAL_SETTINGS_MAX_BYTES` (16,384) of compact JSON, a quarter of the server's 64 KiB. Over either, the oldest earlier start after the first is dropped and counted in `earlier_starts_left_out`; the first start (the one the replicas began under) and the latest are always kept. A start whose manifest was written before the settings were recorded sets `earlier_starts_not_recorded`, which stays.

## Consequences

One start's block is at most about 6 KB (ten entries of a 256-character value and a 200-character warning), so the first and the latest always fit.

## Where

- sdk/src/tensorquill/manifest.py
