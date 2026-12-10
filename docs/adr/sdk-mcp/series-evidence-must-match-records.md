# A series is read from the records, and an evidence file's samples or flags are used only when they judged those same records

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

An evidence file can be another rank's or run's, or not say whose (lane U7, Nov 19, 2026: rank 0's samples were answered as rank 1's), or be of records that changed after it was written (BUG-25, wave AO: the capture grew and the file's older samples answered). Compact evidence keeps samples only around its incidents (CLI-06, Nov 18, 2026).

## Decision

With the records held, a router's series is read from them, and only its overloaded and dead flags come from a compact file's samples: the flags are the detectors' as the file has them, since a rebuild from the records could use other thresholds or detectors than the ones that wrote it. The counts the compact file kept have to be the counts the records hold now, so a later attempt under the same run ID that draws other shares does not keep the old alerts. A local evidence file does not name the attempt it judged; a judge's report does and that number is kept in the compact file, so the report is not used for a later attempt even when the kept steps still have its counts. Evidence of another rank or run, or of changed records, is not used: the rank is read from its own records and judged on them where they are a capture, with a note.

## Consequences

An answer never shows another rank's, run's or attempt's flags as this one's.

## Where

- sdk/src/tensorquill/mcp_series.py
