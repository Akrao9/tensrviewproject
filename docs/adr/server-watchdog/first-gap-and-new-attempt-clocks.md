# A rank's first gap counts from its start, and a new attempt's clocks from its claim, never from an earlier attempt's last batch

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The silence threshold is a multiple of the rank's gaps between batches. Before a second batch arrives, the time to the first batch is all there is to judge a slow job by (it holds the same number of steps). RS08's open part: until Nov 19, 2026 a new attempt's time since progress was counted from the earlier attempt's last batch, over the whole downtime. RS06: until Nov 19, 2026 a new attempt's first beat closed a dead attempt's evaluation phase as a pause over the whole downtime, and `recommended_silent_seconds` was twice that.

## Decision

In `Watchdog::batch` the first gap is measured from `attempt_since` (a new attempt's first heartbeat), else from the last progress, else from the rank's creation. Whether the rows start a new attempt is decided before `attempt` is taken, because a heartbeat may already have raised it; a new attempt's first stored rows (one resumed from an earlier checkpoint may store steps below the earlier attempt's) give the rank its step from then on. In `Progress::take_attempt`, `last_progress` is set to the claim, so the status counts time since progress from then; the phase is reset to train at the claim, so the time between attempts is a pause of neither. The status marks such a rank `attempt_without_steps` with `last_step` null.

## Consequences

While the attempt has no batch only the status shows that time; its first gap is measured from `attempt_since`. RS06 is held by the test at server/src/watchdog/tests.rs:2059. The module notes of watchdog.rs (A job started again) state the status side.

## Where

- server/src/watchdog.rs
- server/src/watchdog/progress.rs
- server/src/watchdog/status.rs
