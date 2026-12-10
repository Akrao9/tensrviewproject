# A series reads one run's records resolved across attempts as the detectors resolve them

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Several bugs came from a series or a step range read differently from the detectors: BUG-20 (a rollback can leave out every training record of the older attempt, losing the attempts' order); E2, lane V5, Nov 19, 2026 (the last step was the highest of every attempt); lane AD5, Nov 21, 2026 (the series held both runs' rows, a step twice where both had it).

## Decision

rank_records reads every attempt, takes the attempts' order from the whole stream before any record is resolved away (attempts_first_seen), then resolves the attempts as load_records does (resolve_attempts); the scalar-only records are set apart and put in the order their points stand (scalar_points_in_order), which merged_scalar_points keeps; the step records are put in step order. Records of several run IDs are refused (check_one_run), as list_incidents and get_incident refuse them through the detectors; the scalar-only records are of the run too. open() gives the run as it stands: what a resume rolled back is left out (resolve_attempts), every record written is counted apart when that differs (steps_all_attempts), and a scalar-only record is no step (WAVE_AL_CONTRACT.md section 4.6). A store or capture's records file is found beside an evidence file in the plain form first, as every reader of a folder takes it first (sink.records_stem).

## Consequences

The refusal of several run IDs is the readers' common answer today, not a ruling on whether one run should be picked instead.

## Where

- sdk/src/tensorquill/mcp_source.py
