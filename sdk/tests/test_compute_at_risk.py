"""Compute at risk (Dec 10, 2026): the hours of a rank's device from the
record at its first incident's step to its last record, read from each record's `ts` and labelled "at risk", never
"wasted" (a run abandoned or rolled back, which nothing here can tell).

Held here: the number and its fields; null with no incident; null with the reason for a `ts` missing, not a number or
going backwards at either end; the first incident as the runs list picks it (the smallest whole `step`); the prefix
rule (`RankJudge` fed in pieces gives what `build_evidence` gives); the summary's line beside the first incident and
its words for evidence read from a store's report; the key left out of the judge's report; and the sum over the ranks
of `combine_rank_evidence`.
"""

from __future__ import annotations

import math

import pytest

from tensorquill import evidence as ev
from tensorquill import judge as jd

from _records import record
from test_rank_judge import _hold_the_prefix_rule

HOUR = 3600.0


def _stalled(steps: int = 12, stall_at: int = 5, ts=lambda s: 1000.0 + 60.0 * s, **more) -> list[dict]:
    """A run of `steps` steps drawing a batch a step, that draws none from `stall_at` for three steps (a
    `data_stalled` incident dated at `stall_at`); each record's `ts` is `ts(step)`, left out where it gives
    `None`, written as it is otherwise."""
    out = []
    for step in range(steps):
        drawn = stall_at <= step < stall_at + 3
        data = {"batches": 0} if drawn else {"batches": 1, "batch_hash": f"v2:{step:016x}"}
        made = record(step, data=data, **more)
        value = ts(step)
        if value is None:
            del made["ts"]
        else:
            made["ts"] = value
        out.append(made)
    return out


def test_no_incident_reads_null():
    evidence = ev.build_evidence([record(s, data={"batches": 1, "batch_hash": f"v2:{s:016x}"}) for s in range(10)])
    assert evidence["incidents"] == [] and evidence["compute_at_risk"] is None


def test_the_hours_run_from_the_record_at_the_first_incident_to_the_last_record():
    evidence = ev.build_evidence(_stalled())
    [incident] = evidence["incidents"]
    assert (incident["kind"], incident["step"]) == ("data_stalled", 5)
    assert evidence["compute_at_risk"] == {
        "label": "at risk", "hours": (60.0 * 11 - 60.0 * 5) / HOUR, "since_step": 5, "since_ts": 1300.0,
        "until_step": 11, "until_ts": 1660.0, "incident": "data_stalled"}


def test_the_first_incident_is_the_one_with_the_smallest_whole_step():
    records = _stalled(steps=30, stall_at=20)
    for made in records:
        if made["step"] == 3:
            made["grad_norm"] = float("nan")
    evidence = ev.build_evidence(records)
    steps = sorted(i["step"] for i in evidence["incidents"])
    assert steps[0] == 3 and evidence["compute_at_risk"]["since_step"] == 3
    assert evidence["compute_at_risk"]["incident"] == min(evidence["incidents"], key=lambda i: i["step"])["kind"]


@pytest.mark.parametrize("name,ts,why", [
    ("missing at the incident", lambda s: None if s == 5 else 1000.0 + s, "the record at step 5 has no ts"),
    ("missing at the end", lambda s: None if s == 11 else 1000.0 + s, "the record at step 11 has no ts"),
    ("text at the incident", lambda s: "1005" if s == 5 else 1000.0 + s, "the record at step 5 has a ts that is not a number"),
    ("a bool at the end", lambda s: True if s == 11 else 1000.0 + s, "the record at step 11 has a ts that is not a number"),
    ("infinite at the end", lambda s: math.inf if s == 11 else 1000.0 + s, "the record at step 11 has a ts that is not a number"),
    ("backwards at the incident", lambda s: 900.0 if s == 5 else 1000.0 + s, "the ts at step 5 is before the ts of the record before it"),
    ("backwards at the end", lambda s: 1003.0 if s == 11 else 1000.0 + s, "the ts at step 11 is before the ts of the record before it"),
    ("the end before the incident", lambda s: 900.0 + s if s >= 6 else 1000.0 + s,
     "the ts of the last record (step 11) is before the ts at step 5: the clock went backwards"),
])
def test_a_ts_that_cannot_be_read_gives_null_with_the_reason_never_a_number(name, ts, why):
    found = ev.build_evidence(_stalled(ts=ts))["compute_at_risk"]
    assert found["hours"] is None and found["since_step"] == 5 and found["label"] == "at risk", name
    assert why in found["reason"], (name, found["reason"])


def test_the_end_before_the_incident_with_nothing_between_gives_null():
    records = _stalled(steps=8, ts=lambda s: 1000.0 + s if s < 7 else 1000.0)
    found = ev.build_evidence(records)["compute_at_risk"]
    assert found["hours"] is None and "before" in found["reason"]


@pytest.mark.parametrize("name,records", [
    ("clean", _stalled()),
    ("a ts missing at the incident", _stalled(ts=lambda s: None if s == 5 else 1000.0 + s)),
    ("a resume", _stalled(steps=10) + [record(s, attempt=2, data={"batches": 1, "batch_hash": f"v2:{s:016x}"})
                                       for s in range(10, 16)]),
])
def test_the_prefix_rule_holds(name, records):
    assert _hold_the_prefix_rule(name, records) > 0


def test_the_summary_gives_one_line_beside_the_first_incident():
    evidence = ev.build_evidence(_stalled())
    lines = ev.incident_summary(evidence).splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("Compute at risk"))
    assert lines[at] == ("Compute at risk since the first incident (data_stalled at step 5): 0.10 hours of this rank's"
                         " device, to its last record at step 11.")
    assert not any("wasted" in line.lower() for line in lines)


def test_the_line_follows_the_lines_of_the_first_incident_not_the_first_listed():
    records = _stalled(steps=30, stall_at=20)
    for made in records:
        if made["step"] == 3:
            made["grad_norm"] = float("nan")
    lines = ev.incident_summary(ev.build_evidence(records)).splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("NaN or Inf at step 3"))
    after = next(i for i in range(first + 1, len(lines)) if not lines[i].startswith(" "))
    assert lines[after].startswith("Compute at risk since the first incident (non_finite at step 3)")
    stall = next(i for i, line in enumerate(lines) if line.startswith("No data progress from step 20"))
    assert stall < first and sum(line.startswith("Compute at risk") for line in lines) == 1


def test_the_summary_says_why_there_is_no_number():
    evidence = ev.build_evidence(_stalled(ts=lambda s: None if s == 5 else 1000.0 + s))
    [line] = [line for line in ev.incident_summary(evidence).splitlines() if line.startswith("Compute at risk")]
    assert line == ("Compute at risk since the first incident (data_stalled at step 5): not known, as the record at step"
                    " 5 has no ts.")


def test_evidence_read_from_a_stores_report_says_not_available_never_zero(tmp_path):
    from test_judge_report import _read_back

    got, want, report = _read_back(tmp_path, _stalled())
    assert "compute_at_risk" not in report and "compute_at_risk" not in got and want["compute_at_risk"]["hours"] > 0
    assert got["detection"]["source"] == "server"
    [line] = [line for line in ev.incident_summary(got).splitlines() if line.startswith("Compute at risk")]
    assert line == "Compute at risk: not available from a store's report."


def test_the_judges_report_does_not_carry_it():
    evidence = ev.build_evidence(_stalled())
    report = jd.report_from_evidence(evidence, attempt=1, last_step=11, steps=12)
    assert "compute_at_risk" not in report


def _rank(records, rank):
    return [{**made, "rank": rank} for made in records]


def test_the_ranks_hours_are_summed_as_rank_hours():
    per_rank = {0: ev.build_evidence(_rank(_stalled(), 0)), 1: ev.build_evidence(_rank(_stalled(stall_at=2), 1)),
                2: ev.build_evidence(_rank([record(s, data={"batches": 1, "batch_hash": f"v2:{s:016x}"})
                                            for s in range(10)], 2))}
    found = ev.combine_rank_evidence(per_rank)["compute_at_risk"]
    assert found == {"label": "at risk", "unit": "rank-hours, one device a rank",
                     "rank_hours": (360.0 + 540.0) / HOUR, "since_step": 2, "since_rank": 1,
                     "ranks": {"0": 360.0 / HOUR, "1": 540.0 / HOUR}, "ranks_without_incident": [2]}


def test_a_rank_without_a_number_makes_the_sum_null_with_the_rank_named():
    broken = ev.build_evidence(_rank(_stalled(ts=lambda s: None if s == 5 else 1000.0 + s), 1))
    from_store = ev.build_evidence(_rank(_stalled(), 2))
    del from_store["compute_at_risk"]
    from_store["detection"] = {"source": "server"}
    found = ev.combine_rank_evidence({0: ev.build_evidence(_rank(_stalled(), 0)), 1: broken})["compute_at_risk"]
    assert found["rank_hours"] is None and found["reason"] == "rank 1: the record at step 5 has no ts"
    found = ev.combine_rank_evidence({0: ev.build_evidence(_rank(_stalled(), 0)), 2: from_store})["compute_at_risk"]
    assert found["rank_hours"] is None and found["reason"] == "rank 2: not available from a store's report"


def test_the_run_line_gives_the_rank_hours_and_names_the_ranks_not_counted():
    per_rank = {0: ev.build_evidence(_rank(_stalled(), 0)), 1: ev.build_evidence(_rank(_stalled(stall_at=2), 1)),
                2: ev.build_evidence(_rank([record(s, data={"batches": 1, "batch_hash": f"v2:{s:016x}"})
                                            for s in range(10)], 2))}
    combined = ev.combine_rank_evidence(per_rank, unknown_ranks={3: "no records"})
    assert combined["compute_at_risk"]["ranks_unknown"] == [3]
    assert ev.run_compute_at_risk_line(combined) == (
        "Compute at risk since the run's first incident (step 2, rank 1): 0.25 rank-hours, one device a rank, each"
        " rank from its own first incident; rank 2 had no incident and is not counted; rank 3 is unknown and not"
        " counted.")


def test_no_rank_with_an_incident_reads_null():
    clean = [record(s, data={"batches": 1, "batch_hash": f"v2:{s:016x}"}) for s in range(10)]
    assert ev.combine_rank_evidence({0: ev.build_evidence(clean)})["compute_at_risk"] is None


def _spiked(steps: int = 30, at: int = 15, **more) -> list[dict]:
    """`_stalled`'s run with a gradient norm of 1 on every step and 100 at `at`: a `grad_spike` there."""
    return [{**made, "grad_norm": 100.0 if made["step"] == at else 1.0} for made in _stalled(steps=steps, **more)]


def test_an_observation_puts_no_compute_at_risk():
    """Dec 13, 2026 (docs/adr/sdk-evidence/grad-spike-an-observation.md): an observation claims no failure, so a rank
    whose only incident is a gradient spike has none, and one with a spike before a data stall counts from the stall."""
    alone = ev.build_evidence(_spiked(stall_at=100))
    assert [(i["kind"], i["step"], i["class"]) for i in alone["incidents"]] == [("grad_spike", 15, "observation")]
    assert alone["compute_at_risk"] is None
    assert not [line for line in ev.incident_summary(alone).splitlines() if line.startswith("Compute at risk")]
    both = ev.build_evidence(_spiked(stall_at=20))
    assert sorted((i["kind"], i["step"]) for i in both["incidents"]) == [("data_stalled", 20), ("grad_spike", 15)]
    assert both["compute_at_risk"] == {
        "label": "at risk", "hours": (60.0 * 29 - 60.0 * 20) / HOUR, "since_step": 20, "since_ts": 2200.0,
        "until_step": 29, "until_ts": 2740.0, "incident": "data_stalled"}


def test_a_store_report_or_a_view_of_observations_only_has_no_line():
    spike = {"kind": "grad_spike", "class": "observation", "step": 3}
    nan = {"kind": "non_finite", "class": "invariant", "step": 4}
    store = {"detection": {"source": "server"}}
    assert ev.compute_at_risk_line({**store, "incidents": [spike]}) is None
    assert ev.compute_at_risk_line({**store, "incidents": [spike, nan]}) == "Compute at risk: not available from a store's report."
    assert ev.run_compute_at_risk_line({"incident_groups": [{"incident": spike}], "run_incidents": []}) is None
    assert ev.run_compute_at_risk_line({"incident_groups": [{"incident": spike}, {"incident": nan}]}) == (
        "Compute at risk: not available from a store's report.")
    from_store = {**store, "incidents": [spike]}
    found = ev.combine_rank_evidence({0: ev.build_evidence(_rank(_stalled(), 0)), 1: from_store})["compute_at_risk"]
    assert (found["rank_hours"], found["ranks_without_incident"]) == (360.0 / HOUR, [1])


def test_a_stall_still_puts_compute_at_risk_though_it_is_an_observation():
    """A stalled job and a silent rank are observations, and compute at risk counts from them as before Dec 13, 2026:
    a hang is where device hours go while nothing is sent (`no_compute_at_risk_kinds`)."""
    assert {"job_stalled", "rank_silent"} <= ev.observation_kinds()
    assert not {"job_stalled", "rank_silent"} & ev.no_compute_at_risk_kinds() and "grad_spike" in ev.no_compute_at_risk_kinds()
    status = {"schema_version": 1, "summary": "stalled", "server_running": True, "refresh_seconds": 1.0,
              "written_at_ms": 1, "world_size": 1,
              "ranks": [{"rank": 0, "state": "silent", "last_step": 20, "attempt": 1, "severity": "critical"}]}
    found = ev.build_evidence(_stalled(stall_at=100), watchdog=status)
    assert [(i["kind"], i["step"]) for i in found["incidents"]] == [("job_stalled", 20)]
    assert (found["compute_at_risk"]["incident"], found["compute_at_risk"]["since_step"]) == ("job_stalled", 20)
    store = {"detection": {"source": "server"}}
    assert ev.compute_at_risk_line({**store, "incidents": [{"kind": "job_stalled", "step": 20}]}) == (
        "Compute at risk: not available from a store's report.")
    assert ev.run_compute_at_risk_line({"incident_groups": [], "run_incidents": [{"kind": "job_stalled", "step": 20}]}) == (
        "Compute at risk: not available from a store's report.")
