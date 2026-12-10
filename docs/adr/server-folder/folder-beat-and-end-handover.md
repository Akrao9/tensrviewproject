# When the folder follower hands on a session's beat and end

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A beat names its session's attempt, which ingest places first in the rank's attempt order.

## Decision

The beat waits for the backlog to be read once; but a rank that waits on ingest before that hands it on when the file's first line names that attempt too, so it is ahead of no older attempt's rows. While the backlog is read, whether liveness is judged is still said. A file grown past its end, or whose end marker is gone, is written by a new session: its end is cleared and it is followed again.

## Consequences

An older attempt's rows are never ordered after a newer beat, and a reopened file is followed.

## Where

- server/src/folder/follow.rs
