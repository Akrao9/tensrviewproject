# At a restart every unfinished rank gets a fresh window, while the ages the status shows are kept

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Decided Nov 17, 2026. A rank's stream is gone with the server process.

## Decision

Every rank that was not finished has its verdict clocks start again at the restart, so it is not called stopped, nor critical, before its sender has had the time a new rank gets. The age of the stream's last change is kept for a stream that had finished or dropped (one that was open is dropped now, by the restart): that age is shown and gives up a run (`abandon`), while verdicts count from the restart (`from`).

## Consequences

Stated in the module notes of watchdog.rs (A restart does not forget what the server saw).

## Where

- server/src/watchdog/progress.rs
