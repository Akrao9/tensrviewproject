"""Lane AO-4 (wave AO): two kinds of record the Rust detectors once misread, judged by the Python detectors.

- BUG-01: a router's counts are signed 64-bit integers, and Python sums them as integers that do not
  overflow, so a router whose counts sum past the range of i64 is read as one that routed tokens, and a
  window's shares are exact.
- BUG-10: a probe whose `attention` is not an object keeps its `error` and `not_run` (`unavailable`,
  degraded); the rest of the probe is read as written.
- `memory_growth` subtracts recorded byte counts past the range of i64 and still finds the growth.

Until Nov 30, 2026 each record here was also judged by the Rust detectors and the two verdicts compared; the
comparisons went with them. What the comparisons alone held is held by `test_counts_past_int64_and_past_a_float.py`
(the MoE sums and memory readings past i64) and `test_unreadable_entries_in_python.py` (the probes).
`MOE_CASES` and `MEMORY_CASES` are read by `test_judge_worker.py`. Needs neither pyarrow nor the server binary.
"""

from __future__ import annotations

import json
import math

import pytest

from tensorquill.evidence import build_evidence

INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1


def _moe(steps: list[list[int]], top_k: int) -> list[dict]:
    return [{"run_id": "r", "rank": 0, "step": step, "moe": {"router": counts}, "moe_top_k": {"router": top_k}}
            for step, counts in enumerate(steps)]


def _verdict(evidence: dict) -> dict:
    """What the findings change: the run's state, the incidents, the MoE and attention kinds' values,
    and the `not_checked` entries."""
    checks = evidence["kind_checks"]
    return {
        "state": evidence["run_state"]["state"],
        "incidents": [(i["kind"], i.get("step"), i.get("overloaded"), i.get("dead"), i.get("experts"))
                      for i in evidence["incidents"]],
        "kinds": {kind: checks[kind]["value"] for kind in
                  ("moe_imbalance", "starved_experts", "attention_collapse", "attention_uniform",
                   "attention_logit_growth")},
        "not_checked": sorted(json.dumps(entry, sort_keys=True) for entry in evidence.get("not_checked", [])),
    }


# Counts whose sums pass the range of i64: a step's (2**63, -2**64, 2**64), the starved window's
# (three steps of 2**62 + 1, with a window of 3), and a top-k router's baseline (ten steps of 2**62).
# Every count is a power of two or 1, so each share is exact.
MOE_CASES = {
    "a step past i64::MAX": (_moe([[2**62, 2**62]], 1), {}),
    "a step below i64::MIN": (_moe([[INT64_MIN, INT64_MIN]], 1), {}),
    "a step of 2**64": (_moe([[INT64_MAX, INT64_MAX, 2]], 1), {}),
    "the starved window": (_moe([[2**62, 1]] * 3, 1), {"starve_window": 3}),
    "the top-k baseline": (_moe([[2**59] * 8] * 10 + [[2**61, 2**61, 0, 0, 0, 0, 0, 0]], 4), {}),
}


def test_the_sums_are_what_python_sums() -> None:
    # The findings' record: healthy, and the step's tokens are the exact sum.
    records, options = MOE_CASES["a step past i64::MAX"]
    python = build_evidence(records, **options)
    assert python["run_state"]["state"] == "healthy"
    assert python["samples"][0]["routed_tokens"] == 2**63
    # A negative count refuses its router (Dec 4, 2026; before, the sample summed -2**64 tokens and was missing).
    python = build_evidence(MOE_CASES["a step below i64::MIN"][0])
    assert python["samples"][0]["routed_tokens"] == 0 and python["samples"][0]["missing"] is True
    assert [(item["check"], item["routers"]) for item in python["not_checked"]] == [("router", ["router"])]
    python = build_evidence(MOE_CASES["the starved window"][0], **MOE_CASES["the starved window"][1])
    assert python["samples"][2]["starved"] == [2]
    python = build_evidence(MOE_CASES["the top-k baseline"][0])
    assert [i["kind"] for i in python["incidents"]] == ["moe_imbalance"]


def _shares_apart(evidence: dict) -> tuple[dict, list[float]]:
    """The verdict with each starved expert's `window_share` taken out, and the shares."""
    verdict, shares = _verdict(evidence), []
    for incident in evidence["incidents"]:
        for expert in incident.get("experts") or []:
            shares.append(expert["window_share"])
    verdict["incidents"] = [(kind, step, over, dead, experts and [
        {key: value for key, value in expert.items() if key != "window_share"} for expert in experts])
        for kind, step, over, dead, experts in verdict["incidents"]]
    return verdict, shares


def test_counts_within_i64_are_judged_as_before() -> None:
    # Large counts whose every sum fits: one starved expert, found at step 49 when the starved window (50 records,
    # `starve_window`) is first full, its window share the quotient of the exact integer sums over that window's
    # records, steps 0 to 49, correctly rounded (Python divides the exact sums), and each step's tokens the exact sum.
    steps = [[2**55 + 3 * s, 2**55 - s, 2**54, 7] for s in range(60)]
    python = build_evidence(_moe(steps, 1))
    verdict, shares = _shares_apart(python)
    assert len(shares) == 1
    [starved] = [i for i in python["incidents"] if i["kind"] == "starved_experts"]
    assert starved["step"] == 49 and python["starve_window"] == 50
    window = steps[:50]
    assert shares[0] == 7 * 50 / sum(map(sum, window))  # int / int: the exact quotient, rounded once
    assert [s["routed_tokens"] for s in python["samples"]] == [sum(c) for c in steps]


def test_the_findings_probe_is_degraded() -> None:
    records = [{"run_id": "r", "rank": 0, "step": 0, "probe": {"error": "CUDA OOM", "attention": None}}]
    evidence = build_evidence(records)
    assert evidence["run_state"]["state"] == "degraded"
    assert evidence["kind_checks"]["attention_collapse"]["value"] == "unavailable"


def test_a_probe_with_attention_is_read_as_before() -> None:
    good = {"attention": {"blocks.0.attn": {"entropy_share": [0.6, 0.62], "max_logit": [2.0, 2.1]}}}
    records = [{"run_id": "r", "rank": 0, "step": step, "probe": good} for step in range(5)]
    python = build_evidence(records)
    assert _verdict(python)["state"] == "healthy" and not python["incidents"]
    assert python["kind_checks"]["attention_collapse"]["value"] == "checked"


def _memory(readings: list[int], total: int) -> list[dict]:
    return [{"run_id": "r", "rank": 0, "step": step, "system": {"cuda": {"allocated": allocated, "total": total}}}
            for step, allocated in enumerate(readings)]


# `memory_growth` subtracts recorded byte counts: the rise of six readings, and what is left to `total`.
MEMORY_CASES = {
    "a rise past i64": _memory([INT64_MIN, -(2**62), 0, 2**61, 2**62, INT64_MAX], 2**34),
    "a total below allocated by more than i64": _memory([(1 + k) * 100 * 2**20 for k in range(6)], INT64_MIN),
    "within i64": _memory([(1 + k) * 2**30 for k in range(6)], 2**34),
}


@pytest.mark.parametrize("name", list(MEMORY_CASES))
def test_memory_growth_past_i64_is_found(name: str) -> None:
    python = build_evidence(MEMORY_CASES[name])
    assert [i["kind"] for i in python["incidents"] if i["kind"] == "memory_growth"] == ["memory_growth"]
