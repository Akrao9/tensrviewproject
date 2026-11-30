"""Lane AJ-1, A3 and A5: the shared cases (`fixtures/wave_aj/cases.json`) through the Python detectors. Each
case must give what is written in its `expect`, and the same as it gives for its `clean_records`.

Until Nov 30, 2026 the cases also ran through three Rust paths (the raw report, the SDK in Rust mode and a live
server's own report); those went with the Rust detectors, and the cases' `rust_raw`, `rust_sdk` and
`live_server` paths have no reader now. The same Python path is held by `test_wave_aj_cases_in_python.py` too.
Needs neither pyarrow nor the server binary."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tensorquill import evidence

CASES = json.loads((Path(__file__).parent / "fixtures" / "wave_aj" / "cases.json").read_text())["cases"]
ENGINE_PATHS = ("python",)
COMPARED = ("incidents", "not_checked", "kind_checks", "run_state", *evidence.MEASUREMENT_BLOCKS)


def _params():
    out = []
    for case in CASES:
        for path in ENGINE_PATHS:
            if path not in case["paths"]:
                continue
            out.append(pytest.param(case, path, id=f"{case['name']}-{path}"))
    return out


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
    if path == "python":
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


def _run(records: list[dict], thresholds: dict | None = None) -> dict:
    return evidence.build_evidence(records, **(thresholds or {}))


@pytest.mark.parametrize(("case", "path"), _params())
def test_every_path_reports_what_the_case_expects_and_what_its_clean_records_give(case, path):
    thresholds = case.get("thresholds")
    got = _run(case["records"], thresholds)
    _check(got, case["expect"], path)
    if case["clean_records"] is not None:
        clean = _run(case["clean_records"], thresholds)
        assert _text(_part(got)) == _text(_part(clean))
