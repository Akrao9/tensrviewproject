# How the timed flusher and the stop interact

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The timed flusher runs rounds over ranks; the judge intake may have a call in progress at stop.

## Decision

After `stop`, a rank the current round has not started on is left to `shutdown`, so a stop waits for the writes in progress, not for a whole round. At stop, taking the intake lock lets a judge's call in progress end before the last statuses are written; calls after it are refused.

## Consequences

Stops are prompt and the last statuses include any report in progress.

## Where

- server/src/ingest/flush.rs
