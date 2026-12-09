"""Regression tests for Phase 2 fixes from audit_gemini.md (F-03, F-08, F-11, F-14, F-19, F-20)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import tensorquill as tq
from tensorquill import evidence as ev
from tensorquill import evidence_all_ranks as ear
from tensorquill import judge as judge_mod
from tensorquill import manifest as mf
from tensorquill import mcp_render
from tensorquill import runs_rows
from tensorquill import tracker


def test_f03_attach_pending_and_drain_traced_handle_empty_ring(tmp_path):
    """If a signal handler's close()/flush() empties _ring_scalars or _ring_checkpoint between
    reading the newest row and writing back to [-1], none of _drain_traced_held, _attach_pending,
    or _attach_pending_load raises IndexError."""
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = tq.init(model, sink=tq.JsonlSink(tmp_path / "r.jsonl"), every=4)
    try:
        x = torch.randn(2, 4)
        model(x).sum().backward()
        opt.step()
        opt.zero_grad()

        # Simulate a signal handler clearing the ring right after _newest_scalars() returns a row.
        orig_newest = session._newest_scalars

        def clear_on_newest():
            row = orig_newest()
            session._ring_scalars.clear()
            return row

        session._late_traced["late_loss"] = 1.25
        session._newest_scalars = clear_on_newest  # type: ignore[method-assign]
        said = session._drain_traced_held()
        assert said is not None and "late_loss" in said

        # Restore ring row, then clear right before _attach_pending writes [-1].
        session._late_said = False
        session._ring_scalars.append({"loss": 0.5})
        session._pending_scalars = {"extra": 2.0}
        with pytest.warns(RuntimeWarning):
            session._attach_pending()

        # _attach_pending_load: simulate _ring_checkpoint emptied before [-1] assignment.
        class _VanishingList(list):
            def __setitem__(self, index, value):
                raise IndexError("ring emptied by signal handler")

        session._ring_checkpoint = _VanishingList([{}])
        session._pending_checkpoint["load"] = {"path": "ckpt.pt"}
        with pytest.warns(RuntimeWarning):
            session._attach_pending_load()
        assert "load" not in session._pending_checkpoint
        # Restore ring lengths so close() exits cleanly without synthetic mismatch.
        session._ring_scalars = [{} for _ in session._steps]
        session._ring_checkpoint = [None for _ in session._steps]
    finally:
        session.close()


def test_f08_bounded_report_preserves_all_kinds_and_stops_413_loop(tmp_path):
    """_bounded_report trims incidents to fit cap while preserving every fired (kind, class)
    and recording the omitted count; Judge._report stops retrying if a 413 persists."""
    incidents = [
        {"kind": "grad_spike", "class": "anomaly", "step": i, "detail": "x" * 200}
        for i in range(40)
    ] + [
        {"kind": "non_finite", "class": "failure", "step": 99, "detail": "y" * 200}
    ]
    made = {
        "schema_version": 1,
        "source": "tensorquill-server",
        "run_id": "r1",
        "rank": 0,
        "attempt": 1,
        "last_step": 100,
        "incidents": incidents,
        "not_checked": [],
        "kind_checks": {},
    }
    full = judge_mod.report_body(made)
    cap = len(full) // 3
    trimmed, body, omitted = judge_mod._bounded_report(made, cap)
    assert len(body) <= cap
    assert omitted > 0
    assert trimmed["incidents_omitted"] == omitted
    kinds = {item["kind"] for item in trimmed["incidents"]}
    assert {"grad_spike", "non_finite"} <= kinds
    assert any(item.get("check") == "report_size" and item.get("reason") == "report_over_cap"
               for item in trimmed["not_checked"])

    # Judge._report must clear state.pending if 413 persists rather than looping forever.
    puts: list[bytes] = []
    worker = object.__new__(judge_mod.Judge)
    worker._said = {}
    worker.log = lambda _msg: None
    worker.report = lambda _folder, _state: dict(made)

    def always_413(_path: str, payload: bytes):
        puts.append(payload)
        return 413, "payload_too_large", "over limit"

    worker.put = always_413  # type: ignore[method-assign]
    state = SimpleNamespace(pending=True)
    worker._report("r1", 0, tmp_path, state)
    assert state.pending is False
    assert len(puts) == 2  # initial PUT + one trimmed retry, then stop


def test_bug2_bounded_report_marks_dropped_kinds_not_checked(tmp_path):
    """When _bounded_report drops every incident of a kind to fit cap, the report names that kind on the
    report_size not_checked entry and marks its kind_checks entry unavailable so every reader agrees."""
    records = [
        {"schema_version": 1, "run_id": "r1", "rank": 0, "attempt": 1, "step": i, "grad_norm": 1.0}
        for i in range(1, 21)
    ] + [
        {"schema_version": 1, "run_id": "r1", "rank": 0, "attempt": 1, "step": 21, "grad_norm": 50.0},
        {"schema_version": 1, "run_id": "r1", "rank": 0, "attempt": 1, "step": 22, "grad_norm": 50.0},
        {"schema_version": 1, "run_id": "r1", "rank": 0, "attempt": 1, "step": 23, "grad_norm": 50.0},
        {"schema_version": 1, "run_id": "r1", "rank": 0, "attempt": 1, "step": 24, "grad_norm": float("nan")},
    ]
    rj = ev.RankJudge(samples=False)
    rj.feed(records)
    report = judge_mod.report_from_evidence(
        rj.evidence(), attempt=1, last_step=24, steps=rj.count, moe_flagged=rj.moe_flagged()
    )
    fired = [item["kind"] for item in report["incidents"]]
    assert "grad_spike" in fired and "non_finite" in fired

    # Pad incident details so one incident fits under partial_cap while both do not, and 0 fit under empty_cap.
    for item in report["incidents"]:
        item["detail"] = "x" * 1500
    full_len = len(judge_mod.report_body(report))
    empty_probe = {**report, "incidents": []}
    empty_len = len(judge_mod.report_body(empty_probe))
    partial_cap = empty_len + 2200
    assert empty_len + 400 < partial_cap < full_len

    def round_trip(body: bytes, sub: str) -> tuple[dict, dict]:
        folder = tmp_path / sub / "runs" / "r1" / "rank=0"
        (folder / "attempt=1").mkdir(parents=True)
        (folder / "attempt=1" / "part-00000001-00000024.parquet").write_bytes(b"")
        (folder / "incidents.json").write_bytes(body)
        status = {
            "schema_version": 1, "summary": "finished", "written_at_ms": int(time.time() * 1000),
            "world_size": 1, "ranks": [{"rank": 0, "state": "finished", "attempt": 1, "last_step": 24}],
        }
        look = ev.read_server_report(folder)
        assert look["state"] == "current"
        return look, ev._report_evidence(folder, look, status)

    # Case 1: partial drop — keeps grad_spike, drops every non_finite incident.
    trimmed, body, omitted = judge_mod._bounded_report(report, partial_cap)
    assert len(body) <= partial_cap
    assert omitted > 0
    kept_kinds = {item["kind"] for item in trimmed["incidents"]}
    assert "grad_spike" in kept_kinds
    assert "non_finite" not in kept_kinds
    size_entries = [item for item in trimmed["not_checked"] if item.get("check") == "report_size"]
    assert len(size_entries) == 1
    assert size_entries[0]["reason"] == "report_over_cap"
    assert size_entries[0]["kinds"] == ["non_finite"]
    nf_check = trimmed["kind_checks"]["non_finite"]
    assert nf_check["value"] == "unavailable"
    assert nf_check["check"] == "report_size"
    assert nf_check["reason"] == "report_over_cap"
    for key in ("records", "records_needed", "enough_history", "needs"):
        assert nf_check[key] == report["kind_checks"]["non_finite"][key]
    assert trimmed["kind_checks"]["grad_spike"]["value"] == "checked"

    _, evidence = round_trip(body, "partial")
    named = ev._kinds_not_checked(evidence["not_checked"])
    assert "non_finite" in named and "grad_spike" not in named
    by_val = ev.kinds_by_value(evidence)
    assert by_val is not None
    assert by_val["unavailable"]["non_finite"] == "report_over_cap"
    assert "non_finite" not in by_val["checked"]
    assert "grad_spike" not in by_val["unavailable"]
    assert any(item["kind"] == "grad_spike" for item in evidence["incidents"])
    assert evidence["run_state"]["state"] == "unhealthy"
    answer: dict = {}
    mcp_render._kinds({"shape": "rank", "evidence": evidence}, answer)
    assert answer["kinds"]["unavailable"]["non_finite"] == "report_over_cap"
    assert "non_finite" not in answer["kinds"]["checked"]
    assert "grad_spike" not in answer["kinds"]["unavailable"]

    # Case 2: full drop — cap forces 0 incidents kept; every fired kind becomes unavailable and run is degraded.
    empty_cap = empty_len + 500
    trimmed_all, body_all, omitted_all = judge_mod._bounded_report(report, empty_cap)
    assert len(body_all) <= empty_cap
    assert trimmed_all["incidents"] == []
    assert omitted_all == len(report["incidents"])
    size_all = [item for item in trimmed_all["not_checked"] if item.get("check") == "report_size"]
    assert len(size_all) == 1
    assert set(size_all[0]["kinds"]) == {"grad_spike", "non_finite"}
    _, evidence_all = round_trip(body_all, "empty")
    assert {"grad_spike", "non_finite"} <= set(ev._kinds_not_checked(evidence_all["not_checked"]))
    by_val_all = ev.kinds_by_value(evidence_all)
    assert by_val_all is not None
    for kind in ("grad_spike", "non_finite"):
        assert by_val_all["unavailable"][kind] == "report_over_cap"
        assert kind not in by_val_all["checked"]
    assert evidence_all["run_state"]["state"] == "degraded"


def test_bug2_bounded_report_keeps_kinds_when_representative_fits_and_preserves_state():
    """When every fired kind keeps at least one incident, report_size omits `kinds` and kind_checks stays
    unchanged; when a kind is dropped, `made` is not mutated, `note` is removed, and an already-unavailable
    kind keeps its original check and reason."""
    incidents = [
        {"kind": "grad_spike", "class": "anomaly", "step": i, "detail": "x" * 300}
        for i in range(10)
    ] + [
        {"kind": "non_finite", "class": "failure", "step": 99, "detail": "y" * 300},
    ]
    made = {
        "schema_version": 1,
        "source": "tensorquill-server",
        "run_id": "r1",
        "rank": 0,
        "attempt": 1,
        "last_step": 100,
        "incidents": incidents,
        "not_checked": [],
        "kind_checks": {
            "grad_spike": {
                "value": "checked",
                "records": 20,
                "records_needed": 13,
                "enough_history": True,
                "needs": "grad_norm",
                "note": "clean-only note",
            },
            "non_finite": {
                "value": "unavailable",
                "records": 20,
                "records_needed": 1,
                "enough_history": True,
                "needs": "grad_norm",
                "check": "columns_not_read",
                "reason": "corrupt_column",
            },
        },
    }
    # Representative-kept trim: omit some grad_spike incidents while keeping both kinds.
    full_len = len(judge_mod.report_body(made))
    rep_cap = full_len // 2
    trimmed, body, omitted = judge_mod._bounded_report(made, rep_cap)
    assert len(body) <= rep_cap
    assert omitted > 0
    assert {"grad_spike", "non_finite"} == {item["kind"] for item in trimmed["incidents"]}
    size_entry = next(item for item in trimmed["not_checked"] if item.get("check") == "report_size")
    assert "kinds" not in size_entry
    assert ev._kinds_not_checked(trimmed["not_checked"]) == {}
    assert trimmed["kind_checks"]["grad_spike"]["value"] == "checked"
    assert trimmed["kind_checks"]["grad_spike"]["note"] == "clean-only note"

    # Full-drop trim: verify immutability of `made`, stripping of `note`, and preservation of existing unavailable.
    empty_len = len(judge_mod.report_body({**made, "incidents": []}))
    drop_cap = empty_len + 250
    dropped, drop_body, drop_omitted = judge_mod._bounded_report(made, drop_cap)
    assert len(drop_body) <= drop_cap
    assert drop_omitted == len(incidents)
    assert dropped["incidents"] == []
    assert made["kind_checks"]["grad_spike"]["value"] == "checked"
    assert made["kind_checks"]["grad_spike"]["note"] == "clean-only note"
    assert dropped["kind_checks"]["grad_spike"]["value"] == "unavailable"
    assert dropped["kind_checks"]["grad_spike"]["check"] == "report_size"
    assert dropped["kind_checks"]["grad_spike"]["reason"] == "report_over_cap"
    assert "note" not in dropped["kind_checks"]["grad_spike"]
    assert dropped["kind_checks"]["non_finite"]["check"] == "columns_not_read"
    assert dropped["kind_checks"]["non_finite"]["reason"] == "corrupt_column"


def test_f11_manifest_and_settings_paths_reject_traversal(tmp_path):
    """local_manifest_path and rank_settings_path reject run IDs with path traversal or separators."""
    records = tmp_path / "run.rank0.jsonl"
    for bad in ("../escape", "a/b", r"a\b", "..", ".", "", "x\x00y"):
        with pytest.raises(ValueError):
            mf.local_manifest_path(records, bad)
        with pytest.raises(ValueError):
            mf.rank_settings_path(records, bad, 1)
    assert mf.manifest_candidates(records, "../escape") == [tmp_path / "run.run.json"]


def test_f14_tracker_store_wait_bounds_hung_rpc(monkeypatch):
    """A hung TCPStore RPC cannot block tracker._call_bounded past the configured timeout."""
    gate = threading.Event()
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        tracker._call_bounded(lambda: gate.wait(30.0), timeout=0.05)
    elapsed = time.monotonic() - started
    gate.set()
    assert elapsed < 1.0


def test_f20_bool_is_not_treated_as_int_in_freshness_and_runs_rows():
    """External JSON booleans for integer fields must not be accepted as 1/0."""
    looks = {
        0: {"freshness": {"judged_to_step": True, "records_to_step": False, "why": "records_newer"}},
    }
    block = ear._all_ranks_freshness({"judged_ranks": [0]}, looks)
    assert block is not None
    assert block["judged_to_step"] is None
    assert block["records_to_step"] is None

    row: dict = {}
    view = {
        "run_state": {"state": "healthy"},
        "kind_checks": {
            "replica_drift": {
                "not_raised": {
                    "not_raised": {"count": True, "spreads": True, "first_step": 1, "last_step": 2},
                    "spread_rows_more": {"rows": True, "first_step": 1, "last_step": 2},
                }
            }
        },
    }
    runs_rows._all_ranks_cells(row, view)
    assert "replica_not_raised" not in row
