# A rank whose capture stopped is judged on its stored steps and never called current or clean

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A capture can stop while training goes on. The server counts such a rank in `ranks_unknown` (Dec 4, 2026; before, Python judged it). `with_run_end` adds a local file's stop notice to evidence built from records.

## Decision

The all-ranks view gives such a rank the look state `capture_stopped` (`CAPTURE_STOPPED_LOOK`): its stored steps are judged and its incidents count, and it is named apart (`capture_stopped_ranks`), never called current or clean. What was judged of it is counted over the kinds read from step records (`KIND_INPUTS`), which its report and its evidence give alike; the other kinds (the run's stalls, the external sources) say nothing of its stored steps. `_AFTER_CAPTURE_STOPPED` lists the reasons `run_state` puts after `capture_stopped`, in its order, so `with_run_end` inserts the reason where `run_state` would.

## Consequences

Held across readers by sdk/tests/test_capture_stopped_every_reader.py. `_AFTER_CAPTURE_STOPPED` must change when `run_state`'s order of reasons does.

## Where

- sdk/src/tensorquill/evidence_rank.py
- sdk/src/tensorquill/evidence_status.py
