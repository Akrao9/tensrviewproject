"""Counts past int64, and numbers too large for a float, in the fields the Python detectors read.

Lane 4H added this file on Nov 30, 2026, so that each rule below keeps a holder when the Rust detectors go.
Until then these records were held only by comparing the engines (`test_engines_int64_router_and_probe.py`,
lane AO-4; lane V7's engine tests; the "both engines" tests of
`test_readers_integer_too_large_for_a_float.py`, wave AO). The values are what `build_evidence` gave on Nov
30, 2026 at commit 9cf4507, where both engines agreed (the comparisons passed with the binary that day).

- BUG-01: a router's counts are summed as integers that do not overflow: a step past int64 is read, one whose
  sum is not above 0 is a router that recorded no tokens, and a share of such sums is the exact quotient.
- Memory growth: byte counts are subtracted as integers, so a rise or a gap to `total` past int64 is judged.
- L7 (lane V7): six memory readings at one repeated step give a rise but no rate.
- An integer too large for a float in `grad_norm`, `clip_grad_norm`, a layer statistic, a parameter's norm,
  `lr`, `data_wait`, `step_time`, `grad_scale` or a CUDA memory count is no value: the run reads as the same
  run without it (held in `test_readers_integer_too_large_for_a_float.py`); here the verdict itself is written.

Needs neither pyarrow nor the server binary.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from tensorquill import evidence_system
from tensorquill.evidence import build_evidence

INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1
BIG = 10**400


def _moe(steps: list[list[int]], top_k: int) -> list[dict]:
    return [{"run_id": "r", "rank": 0, "step": step, "moe": {"router": counts}, "moe_top_k": {"router": top_k}}
            for step, counts in enumerate(steps)]


def _kinds(built: dict) -> dict:
    checks = built["kind_checks"]
    return {kind: checks[kind]["value"] for kind in ("moe_imbalance", "starved_experts")}


# --- BUG-01: a router's counts summed past int64 -------------------------------------------------------------


def test_a_step_past_int64_max_is_read_and_healthy():
    built = build_evidence(_moe([[2**62, 2**62]], 1))
    assert built["run_state"]["state"] == "healthy" and built["incidents"] == []
    assert _kinds(built) == {"moe_imbalance": "checked", "starved_experts": "checked"}
    [sample] = built["samples"]
    assert sample["routed_tokens"] == 2**63 and type(sample["routed_tokens"]) is int
    assert (sample["overloaded"], sample["dead"], sample.get("missing")) == ([], [], None)
    assert sample["diversity"] == pytest.approx(1.0, rel=1e-12)
    assert sample["overload_rule"] == {"rule": "share", "threshold": 0.75}


def test_a_step_below_int64_min_refuses_its_router_for_a_negative_count():
    """Since Dec 4, 2026 a negative count refuses its router by name from that record on (before, a sum of -2**64 read
    as a router that recorded no tokens, under `moe_routing`): its one sample is missing, with no tokens summed."""
    built = build_evidence(_moe([[INT64_MIN, INT64_MIN]], 1))
    assert built["run_state"]["state"] == "degraded" and built["incidents"] == []
    assert _kinds(built) == {"moe_imbalance": "unavailable", "starved_experts": "unavailable"}
    assert built["not_checked"] == [{
        "check": "router", "kinds": ["moe_imbalance", "starved_experts"], "routers": ["router"], "step": 0,
        "steps": {"router": 0},
        "reason": f"router router is not counted: its expert counts on step 0 hold a negative number ([{INT64_MIN},"
                  f" {INT64_MIN}]); a count of tokens is 0 or more, so the router is not judged from that step on"}]
    [sample] = built["samples"]
    assert sample["routed_tokens"] == 0 and sample["missing"] is True and sample["diversity"] is None


def test_a_step_of_2_to_the_64_is_read():
    built = build_evidence(_moe([[INT64_MAX, INT64_MAX, 2]], 1))
    assert built["run_state"]["state"] == "healthy" and built["incidents"] == []
    [sample] = built["samples"]
    assert sample["routed_tokens"] == 2**64 and sample["overloaded"] == [] and sample["dead"] == []
    assert sample["diversity"] == pytest.approx(2 / 3, rel=1e-12)
    assert sample["overload_rule"] == {"rule": "share", "threshold": 0.5}


def test_the_starved_window_sums_past_int64_and_its_share_is_the_exact_quotient():
    built = build_evidence(_moe([[2**62, 1]] * 3, 1), starve_window=3)
    assert built["run_state"]["state"] == "unhealthy"
    [incident] = built["incidents"]
    assert incident["kind"] == "starved_experts" and incident["step"] == 2
    share = float(Fraction(3, 3 * (2**62 + 1)))
    assert incident["experts"] == [{"layer": 1, "router": "router", "expert": 2, "step": 2, "window_share": share}]
    assert [s["starved"] for s in built["samples"]] == [[], [], [2]]
    assert built["samples"][2]["starved_shares"] == {"2": share}
    assert all(s["routed_tokens"] == 2**62 + 1 and s["overloaded"] == [1] for s in built["samples"])


def test_the_top_k_baseline_sums_past_int64():
    built = build_evidence(_moe([[2**59] * 8] * 10 + [[2**61, 2**61, 0, 0, 0, 0, 0, 0]], 4))
    [incident] = built["incidents"]
    assert (incident["kind"], incident["step"], incident["overloaded"], incident["dead"]) == (
        "moe_imbalance", 10, [1, 2], [3, 4, 5, 6, 7, 8])
    assert all(s["routed_tokens"] == 2**62 for s in built["samples"])
    assert built["samples"][10]["overload_rule"] == {"rule": "diversity_drop", "drop": 0.6, "jump": 0.25}
    assert built["samples"][10]["diversity"] == pytest.approx(0.25, rel=1e-12)


def test_counts_within_int64_whose_sums_pass_two_to_the_53_give_the_exact_share():
    """Python divides the exact integer sums; a division of their nearest floats could differ in the last bit
    (the engines' stated difference, AQ5-D5)."""
    steps = [[2**55 + 3 * s, 2**55 - s, 2**54, 7] for s in range(60)]
    built = build_evidence(_moe(steps, 1))
    assert [(i["kind"], i["step"]) for i in built["incidents"]] == [("moe_imbalance", 0), ("starved_experts", 49)]
    assert built["incidents"][0]["overloaded"] == [1, 2]
    [expert] = built["incidents"][1]["experts"]
    window = steps[:50]
    assert expert == {"layer": 1, "router": "router", "expert": 4, "step": 49,
                      "window_share": float(Fraction(7 * 50, sum(sum(c) for c in window)))}
    assert [s["routed_tokens"] for s in built["samples"]] == [sum(c) for c in steps]


# --- memory growth past int64 (held only by comparing the engines until now) ----------------------------------


def _memory(readings: list[int], total: int) -> list[dict]:
    return [{"run_id": "r", "rank": 0, "step": step, "system": {"cuda": {"allocated": allocated, "total": total}}}
            for step, allocated in enumerate(readings)]


def _growth(built: dict) -> dict:
    [incident] = [i for i in built["incidents"] if i["kind"] == "memory_growth"]
    return incident


def test_a_rise_past_int64_is_growth_and_its_rate_is_the_exact_quotient():
    built = build_evidence(_memory([INT64_MIN, -(2**62), 0, 2**61, 2**62, INT64_MAX], 2**34))
    assert built["run_state"]["state"] == "healthy" and [i["kind"] for i in built["incidents"]] == ["memory_growth"]
    assert _growth(built) == {
        "kind": "memory_growth", "class": "observation", "step": 5, "first_step": 0, "allocated_first": INT64_MIN,
        "allocated": INT64_MAX, "readings": 6, "bytes_per_step": (2**64 - 1) / 5, "total": 2**34, "steps_to_total": 0.0}


def test_a_total_below_allocated_by_more_than_int64_leaves_no_steps():
    built = build_evidence(_memory([(1 + k) * 100 * 2**20 for k in range(6)], INT64_MIN))
    assert _growth(built) == {
        "kind": "memory_growth", "class": "observation", "step": 5, "first_step": 0, "allocated_first": 100 * 2**20,
        "allocated": 600 * 2**20, "readings": 6, "bytes_per_step": 100.0 * 2**20, "total": INT64_MIN,
        "steps_to_total": 0.0}


def test_growth_within_int64_as_before():
    built = build_evidence(_memory([(1 + k) * 2**30 for k in range(6)], 2**34))
    assert _growth(built) == {
        "kind": "memory_growth", "class": "observation", "step": 5, "first_step": 0, "allocated_first": 2**30,
        "allocated": 6 * 2**30, "readings": 6, "bytes_per_step": float(2**30), "total": 2**34, "steps_to_total": 10.0}


def test_l7_memory_growth_at_one_repeated_step_has_no_rate():
    """Lane V7's row L7: six readings, all written at step 7, rise by 500 MiB; there is no step to divide by."""
    gib = 1 << 30
    rows = [{"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": 7, "ts": 7.0,
             "system": {"cuda": {"allocated": gib + k * 100 * (1 << 20), "total": 16 * gib}}} for k in range(6)]
    built = build_evidence(rows)
    assert [i["kind"] for i in built["incidents"]] == ["repeated_steps", "memory_growth"]
    assert _growth(built) == {
        "kind": "memory_growth", "class": "observation", "step": 7, "first_step": 7, "allocated_first": gib,
        "allocated": gib + 500 * (1 << 20), "readings": 6, "bytes_per_step": None, "total": 16 * gib,
        "steps_to_total": None}


# --- an integer too large for a float: the verdict itself, not only "as without it" ---------------------------


def _plain_run(place: str) -> list[dict]:
    rows = []
    for step in range(40):
        row = {"schema_version": 1, "run_id": "r", "rank": 0, "step": step, "grad_norm": 1.0,
               "layers": {"blk": {"mean": 0.0, "std": 1.0, "abs_max": 1.0, "zero_frac": 0.0}}, "grad_norms": {"w": 1.0}}
        if step == 20:
            if place == "layer":
                row["layers"]["blk"]["abs_max"] = BIG
            elif place == "parameter":
                row["grad_norms"]["w"] = BIG
            else:
                row[place] = BIG
        rows.append(row)
    return rows


@pytest.mark.parametrize("place", ["grad_norm", "clip_grad_norm", "layer", "parameter"])
def test_such_an_integer_in_a_gradient_or_activation_is_no_value_and_no_non_finite(place):
    built = build_evidence(_plain_run(place))
    assert built["run_state"] == {"state": "healthy", "reasons": []} and built["incidents"] == []


def _timed_run(place: str, value) -> list[dict]:
    rows = []
    for step in range(40):
        row = {"schema_version": 1, "run_id": "r", "rank": 0, "step": step, "grad_norm": 1.0, "data_wait": 0.01,
               "step_time": 0.1, "lr": [0.001], "grad_scale": 1024.0,
               "system": {"nvml": {"throttle": ["sw_thermal"] if step >= 30 else [], "temperature_c": 70,
                                   "sm_clock_mhz": 1500, "power_w": 300.0, "power_limit_w": 400.0}}}
        if step == 20:
            if place == "lr":
                row["lr"] = [value]
            else:
                row[place] = value
        rows.append(row)
    return rows


# The kind whose input count each field is.
READS = {"lr": "resume_lr_change", "data_wait": "input_starvation", "step_time": "input_starvation",
         "grad_scale": "resume_incomplete"}


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("place", ["lr", "data_wait", "step_time", "grad_scale"])
def test_such_an_integer_in_lr_data_wait_step_time_or_grad_scale_leaves_the_throttle_alone(place, sign):
    """The record holding it is not counted among the inputs of the kind that reads the field: 39 of 40 records.
    Read as a huge finite number (1e308) it would be counted, 40. A negative `data_wait` or `step_time` is not
    read either way, so for those two the count is the same whether the integer is no value or a huge negative
    float; there the count holds only that it is not read."""
    built = build_evidence(_timed_run(place, sign * BIG))
    assert [(i["kind"], i["step"]) for i in built["incidents"]] == [("gpu_throttled", 30)]
    kind = READS[place]
    assert built["kind_checks"][kind]["records"] == 39
    assert build_evidence(_timed_run(place, None))["kind_checks"][kind]["records"] == 39
    unread_either_way = sign < 0 and place in ("data_wait", "step_time")
    assert build_evidence(_timed_run(place, sign * 1e308))["kind_checks"][kind]["records"] == (
        39 if unread_either_way else 40)
    assert built["run_state"] == {"state": "healthy", "reasons": [{
        "state": "healthy", "code": "observations", "kinds": ["gpu_throttled"],
        "detail": "1 observation listed, not counted as failures: gpu_throttled"}]}


def _memory_run(place: str, value, steps: int) -> list[dict]:
    rows = []
    for step in range(steps):
        cuda = {"allocated": 100 + step, "reserved": 200, "total": 10_000, "peak_allocated": 150, "alloc_retries": 0,
                "ooms": 0}
        if step == 6:
            cuda[place] = value
        rows.append({"schema_version": 1, "run_id": "r", "rank": 0, "step": step, "grad_norm": 1.0, "system": {"cuda": cuda}})
    return rows


@pytest.mark.parametrize("value", [BIG, -BIG, 2**64], ids=["big", "minus_big", "past_int64"])
@pytest.mark.parametrize("place", ["total", "reserved", "allocated"])
def test_a_memory_count_outside_int64_is_no_count(place, value):
    """A count is an integer within int64 (`evidence_system._count`): such an integer is no count, where 2**63 - 1 at
    the same place is one. The latest reading of a run that ends at the record holding it shows the field as no
    value (`total`, `reserved`), or leaves the whole reading out (`allocated`, without which a reading is none)."""
    assert evidence_system._count(value) is None and evidence_system._count(INT64_MAX) == INT64_MAX
    built = build_evidence(_memory_run(place, value, 12))
    assert built["run_state"] == {"state": "healthy", "reasons": []} and built["incidents"] == []
    latest = build_evidence(_memory_run(place, value, 7))["memory"]
    if place == "allocated":
        assert latest == {"step": 5, "allocated": 105, "reserved": 200, "peak_allocated": 150, "total": 10_000}
    else:
        assert latest["step"] == 6 and latest[place] is None
    held = build_evidence(_memory_run(place, INT64_MAX, 7))["memory"]
    assert held["step"] == 6 and held[place] == INT64_MAX
