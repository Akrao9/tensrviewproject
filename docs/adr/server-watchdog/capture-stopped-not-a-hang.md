# A stopped capture is never read as a hang

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Contract 3 (decided Nov 19, 2026). Once capture stops the work counter stands still whatever training does. Until Nov 19, 2026 a run whose every rank's capture stopped read a suspected hang, or `finished` once its sessions closed.

## Decision

`Progress::state` judges a rank whose capture stopped apart: `capture_stopped` while its beats are fresh or its stream finished; what the stream and beats say of the process still holds, so beats that stop with the stream open read unresponsive (a frozen process) and a dropped stream with no beat since reads as a lost connection. A run whose ranks are all stopped or finished, at least one stopped, reads `capture_stopped`: not finished, nothing watched.

## Consequences

Stated in the module notes of watchdog.rs (Capture stopped).

## Where

- server/src/watchdog/progress.rs
- server/src/watchdog/status.rs
