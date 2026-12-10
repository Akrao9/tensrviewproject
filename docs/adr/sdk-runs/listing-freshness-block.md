# A listing row says, in a freshness block, when its evidence does not cover the newest step its records reach

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

CLI-10, lane AD5, Nov 21, 2026. The reasons (`FRESHNESS_WHY`: `records_newer`, `thresholds_changed`, `nothing_judged`) are the names lane AD1 uses in the watchers, now in `evidence_watch.py`, `evidence_all_ranks.py` and `evidence_status.py` (which defines the same `FRESHNESS_WHY` tuple). Reading the watcher's own `freshness` block is wave AD's seam with the watchers.

## Decision

A row whose evidence does not cover the newest step its records reach has `"freshness": {"current": false, "judged_to_step", "records_to_step", "why"}`; a row whose evidence covers it has no such key, as before the block existed. With `records_newer` the evidence's result is shown as it is, beside the block; with the other two no earlier result is carried over and the state is unknown. The listing reads no threshold, so `thresholds_changed` is never found here: it is named for a reader that gives thresholds, and is handled as `nothing_judged` is. The step an evidence file was judged to is read, in order: from the watcher's own `freshness` block, which it writes exactly when its judgment is not current and which names the step (null: nothing judged); for `detection.source` "server", from `report_last_step`, since that evidence is built from the report the watcher judged from (a current one, or inside its wait the last current one), so either way it is the step judged; for `detection.source` "python", from `stored_last_step`, since the watcher's fallback judged every record it read from the store at that look.

## Consequences

A change to the watchers' `freshness` block or to the `detection` keys (`evidence_status._detection`) must change this reader with it. The module docstring of `runs_freshness.py` pointed at the comment above `FRESHNESS_WHY` for what each reason means; since the comment went it points at this record.

## Where

- sdk/src/tensorquill/runs_freshness.py
