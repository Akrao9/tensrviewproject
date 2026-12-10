# A session whose capture stopped leaves <stem>.stop.json at close, with reason and step

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

WAVE_AS_CONTRACT.md section 5.1 and the owner's Q7 a are the provenance. A session whose capture stopped (`capture.Session._stop`: the sink failed, the writer fell a full queue behind, a flush raised, or the writer had not finished at close) leaves no end marker, so its file looks like a killed job's. On Dec 4, 2026 a notice without a `step` key read "before any step" over a file holding steps.

## Decision

At `close()` it leaves `<stem>.stop.json` with the stop's reason and step, written as the end marker is, by `Session.close`, never at the stop itself, which runs on the training thread. A session that opens the file removes it (`clear_end_marker`), and it holds the file's size, so a notice the file has grown past is no notice. A failure to write it is printed once on stderr, never a warning: it runs on the writer's thread or one of close()'s own, where a warning would land in whatever `catch_warnings` the training thread has open. The reason is capped at `STOP_REASON_CHARS` (40) where written, read and printed, the same cap as the server's `CAPTURE_REASON_CHARS` in server/src/watchdog.rs. The writer always writes the `step` key, null when no step was committed; a reader takes the step only when the key is present and the value is null or a non-negative integer; otherwise the step is not read (`step_not_read`) and the file's last stored step is said instead, where it can be read.

## Consequences

A notice with a missing or bad step no longer claims the stop came before any step.

## Where

- sdk/src/tensorquill/sink.py
