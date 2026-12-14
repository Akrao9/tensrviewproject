# Compute at risk is a rank's hours from its first incident to its last record, kept out of the judge's report, and summed per rank from each rank's own first incident

Status: accepted. Dec 10, 2026.

## Context

Compute at risk is the device time spent since a run's first incident. It is at risk, not wasted: it counts as wasted only once the run is abandoned or rolled back past that point, and nothing in the records says that. Every record carries `ts` (Unix seconds from its host's clock). The evidence has to keep the prefix rule (`RankJudge.evidence()` equals `build_evidence` on everything fed) without keeping records. The judge's report is the frozen seam with the server (protocol 8). `evidence_summary.first_incident` names only the MoE sample of `moe_imbalance`, so it does not say which incident is a rank's first.

## Decision

- The first incident is the one the runs list shows: of the evidence's final incidents (those read from the server's status included), the one with the smallest whole `step`, the first listed on a tie (`first_of_incidents`, the same rule as `runs_rows._first`). A `moe_imbalance` is dated by its `step`, not its `reportable_step`. Since Dec 13, 2026 an incident of the class `observation` is passed over, a stalled job and a silent rank excepted (`no_compute_at_risk_kinds`): it claims no failure, so no compute is at risk since it, and the runs list's first incident can be one that compute at risk does not count from ([grad-spike-an-observation.md](grad-spike-an-observation.md)).
- `compute_at_risk` is `{label: "at risk", hours, since_step, since_ts, until_step, until_ts, incident}`. The span runs from the `ts` of the first record at the incident's step to the `ts` of the rank's last record. The last record is the one at the greatest step, not the greatest `ts`, so that a clock gone backwards is seen. The key is null with no incident. `hours` is null, with `reason`, when a `ts` is missing, not a finite number, or below the record before it at either end, or when the end is before the start. A number is never made from such a `ts`.
- `RankJudge` keeps each counted record's step and `ts` (`_Stamps`, 17 bytes a record), because the first incident is known only when the evidence is built.
- The key is not in the judge's report: `report_from_evidence` picks its keys by name, and the key is listed among those a report does not carry (`NOT_CARRIED` in `test_judge_report.py`). Evidence read from a store's report has no key. The summary then says "not available from a store's report", never zero. Other evidence without the key (written before it) gets no line.
- `combine_rank_evidence` sums the ranks' hours as "rank-hours, one device a rank" and names the run's first incident (`since_step`, `since_rank`). Each rank counts from its own first incident: its `ts` come from its own host, and two hosts' clocks are not compared. A rank with no incident is listed as `ranks_without_incident`, and a rank with no evidence as `ranks_unknown`. Neither is counted. A rank with an incident and no number makes the total null, with that rank named, never a partial sum. The manifest's hardware is not read here. Another lane is adding it, and until then a rank is one device.
- The all-ranks view reads the ranks' reports only, so its summary says the figure is not available from a store's report.

## Consequences

The total undercounts what a coupled job puts at risk: a rank with no incident of its own is not counted, and it is listed. A judge's report, the server and the page carry no compute at risk until the seam changes.

## Where

- sdk/src/tensorquill/evidence_common.py (`_Stamps`, `first_of_incidents`, `compute_at_risk`, `run_compute_at_risk`)
- sdk/src/tensorquill/evidence_rank.py, evidence_summary.py (`compute_at_risk_line`, `run_compute_at_risk_line`), evidence_all_ranks.py
- sdk/tests/test_compute_at_risk.py
