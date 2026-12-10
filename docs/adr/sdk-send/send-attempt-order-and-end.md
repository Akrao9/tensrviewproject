# A rank's files go oldest attempt first, one after another, and only the newest attempt's end is told, with that attempt

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A rank can have several records files from several attempts (resumes). The server reads a told end as the rank's end; an end told for an older attempt, or beside records that name no attempt, would read as a finished run that the server shows ended without notice.

## Decision

`find_files` orders a rank's files by attempt, oldest first (a file with no attempt first), then by name, so the newest attempt's rows and end go last, as they were written. One rank's files are sent one after another in that order, also with --jobs, which sends that many ranks at once; the workers are daemon threads so the main thread only waits and takes Ctrl-C at once. An end marker is told only when it is of the rank's newest attempt among the files sent, and the sender's `attempt` is set to the marker's attempt so the end goes with the attempt it is of, never as another attempt's. A marker of another attempt is not told, and the file's line says so.

## Consequences

The server shows a rank whose newest file's end was not told as ended without notice, unless another file tells its end.

## Where

- sdk/src/tensorquill/send.py
