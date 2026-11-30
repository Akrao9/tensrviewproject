"""The wave AJ shared cases (`fixtures/wave_aj/cases.json`) through the Python detectors: each case gives what its
`expect` says, and the same as its `clean_records` give.

Lane 4H added this file on Nov 30, 2026. Until then the cases' "python" path ran only in
`test_lane_aj1_rust_paths.py`, whose module is skipped without pyarrow and the server binary, so CI's plain jobs
never ran it; it was the only test of these Python expectations (`test_flight_rows_refused_entries.py` reads the
"row" paths). The check is that file's `_check`, copied unchanged for the "python" path, and the case file is
read as it is. Needs neither pyarrow nor the server binary.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tensorquill import evidence

CASES = json.loads((Path(__file__).parent / "fixtures" / "wave_aj" / "cases.json").read_text())["cases"]
COMPARED = ("incidents", "not_checked", "kind_checks", "run_state", *evidence.MEASUREMENT_BLOCKS)
PYTHON = [case for case in CASES if "python" in case["paths"]]


# Copied unchanged from test_lane_aj1_rust_paths.py (Nov 30, 2026).
def _text(value) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _part(doc: dict) -> dict:
    return {key: doc.get(key) for key in COMPARED}


def _check(doc: dict, expect: dict, path: str) -> None:
    incidents = doc.get("incidents") or []
    if "update_spike" in expect:  # an explicit case (no clean control): the update_spike incidents alone
        got = [[i["step"], round(i["grad_norm"], 9), round(i["grad_norm_before"], 9)]
               for i in incidents if i.get("kind") == "update_spike"]
        assert got == [[step, round(now, 9), round(then, 9)] for step, now, then in expect["update_spike"]], incidents
        return
    for block, value in expect.get("blocks", {}).items():  # exact, null for an absent block
        assert doc.get(block) == value, (block, doc.get(block))
    if "incidents" not in expect:
        return
    assert [i["kind"] for i in incidents] == [w["kind"] for w in expect["incidents"]], incidents
    for got, want in zip(incidents, expect["incidents"]):
        for key, value in want.items():
            if key == "parameters":
                assert sorted(got.get("parameters") or {}) == value, got
            else:
                assert got.get(key) == value, (key, got)
    routing = next((n for n in doc.get("not_checked") or [] if n.get("check") == "moe_routing"), None)
    assert (routing["routers"] if routing else None) == expect["moe_routing_not_checked"], doc.get("not_checked")
    if path in ("python", "rust_sdk"):
        assert (doc.get("run_state") or {}).get("state") == expect["run_state"], doc.get("run_state")
    for block, listed in (("weight_jumps", "largest"), ("update_trends", "lowest")):
        if block not in expect:
            continue
        got = doc.get(block)
        assert isinstance(got, dict), (block, got)
        for key, value in expect[block].items():
            if key == listed:
                for got_entry, want_entry in zip(got[listed], value):
                    assert {k: got_entry.get(k) for k in want_entry} == want_entry, (block, got)
            else:
                assert got.get(key) == value, (block, key, got)


def test_the_python_path_covers_every_case_but_the_senders_own():
    assert len(PYTHON) == 27 and [c["name"] for c in CASES if c not in PYTHON] == ["moe_top_k_past_int32_beside_good"]


@pytest.mark.parametrize("case", PYTHON, ids=[case["name"] for case in PYTHON])
def test_the_python_detectors_report_what_the_case_expects_and_what_its_clean_records_give(case):
    thresholds = case.get("thresholds") or {}
    got = evidence.build_evidence(case["records"], detectors="python", **thresholds)
    _check(got, case["expect"], "python")
    if case["clean_records"] is not None:
        clean = evidence.build_evidence(case["clean_records"], detectors="python", **thresholds)
        assert _text(_part(got)) == _text(_part(clean))
