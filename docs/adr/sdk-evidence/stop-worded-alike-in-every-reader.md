# A rank whose capture stopped is worded and counted the same way by every reader

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A capture can stop while training goes on; a stop notice is left beside the file (`sink.read_end_marker`). Since Dec 4, 2026 every reader treats such a rank alike (`capture_stopped_in`, `capture_stopped_words`; held by sdk/tests/test_capture_stopped_every_reader.py).

## Decision

`run_end_line` words the stop through `_stop_said`, as every reader words a stop: a step the notice does not hold as one is said so. In the all-ranks summary, ranks whose capture stopped (`capture_stopped_in`) are unknown from the stop on and their incidents are still counted.

## Consequences

A reader that words a stop on its own, or drops a stopped rank's incidents, breaks the every-reader matrix.

## Where

- sdk/src/tensorquill/evidence_summary.py
