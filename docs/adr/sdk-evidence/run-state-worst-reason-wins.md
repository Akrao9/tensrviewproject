# The four run states, and the worst reason wins

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`evidence["run_state"]` is one word for the whole picture with every reason behind it.

## Decision

healthy: every expected source is current and no invariant or anomaly is listed. degraded: a kind is `unavailable` (a check in `not_checked`, no progress status where one is expected, or a rank whose liveness the server cannot judge: a records folder's rank with no beat file or on a network filesystem); a `not_configured` kind does not degrade a run. unknown: required evidence is stale or missing (no steps judged, a report not current, ranks without a current report, an old status, a stopped server, a status summary other than `active` or `finished`, a stall among them since the stream cannot tell a hang from a pause or a dead sender). unhealthy: an invariant or anomaly is listed, or a kind this version does not know (incidents are never closed). Observations are a reason of their own whose state is healthy. The worst reason wins; healthy is only what is left when nothing was found against it, and any status summary or report state not named reads unknown. `RANK_STATES` lists the rank states a server writes (`RankState`, now in server/src/watchdog/progress.rs, and contract 3's `capture_stopped`); a reader meeting another says so and never calls the run healthy.

## Consequences

History: the comment named `RankState` in watchdog.rs; it moved to watchdog/progress.rs in the Dec 7, 2026 split.

## Where

- sdk/src/tensorquill/evidence_status.py
