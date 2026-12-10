# The runs listing takes a rank's capture stop as every reader does, from the file's end as it is now

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The one decision on a rank whose capture stopped is `evidence.capture_stopped_in` (Dec 4, 2026), which every reader takes. A stop notice can be written after a rank's evidence file. WAVE_AS_CONTRACT.md 5.1.

## Decision

The listing reads each rank file's end as it is now (`sink.read_end_marker`), not as its evidence file found it: a stop notice written after the evidence file makes the run state say so (`evidence.with_run_end`) and is the rank's stop all the same. A rank whose capture stopped is among the unknown ranks, named with its stop, its incidents counted, for local and store runs alike. A rank judged up to its capture's stop (`judged_to_stop_ranks`) had its stored steps judged, so its incidents, or none, are known. A stop notice is the rank's stop whether or not an evidence file was written beside its file, and the row's evidence names it. In the run's end a rank with a stop notice is not closed, and is named with its reason and step, so the listing does not read it as merely cut off; the reason is capped and the step given only where it is one, as `capture_stopped_in` gives them.

## Consequences

The listing agrees with the other readers on a stopped rank (sdk/tests/test_capture_stopped_every_reader.py).

## Where

- sdk/src/tensorquill/runs_rows.py
