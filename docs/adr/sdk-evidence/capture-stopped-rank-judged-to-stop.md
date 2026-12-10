# A rank whose capture stopped while training went on is judged on its stored steps, keeps its incidents, and is unknown from the stop on

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Since Dec 4, 2026 (`capture_stopped_in`), the same rule in every reader, as `run_state` and the server count it.

## Decision

Such a rank is named from the server's status or a local file's stop notice (`run_end`), with its stop, whatever else leaves it unknown (look state `capture_stopped`). Its incidents on the steps it stored count as any rank's; nothing is judged there after its stop, and it is unknown from the stop on, never judged, current or clean. The ranks whose stored steps give the last step and what was checked are the judged ones, else, when every rank stopped, those judged up to their stop, whose stored steps were judged all the same; those stored steps count as steps judged for the run state.

## Consequences

A stopped capture never makes a rank read as healthy, and the incidents it found before the stop are not lost.

## Where

- sdk/src/tensorquill/evidence_all_ranks.py
