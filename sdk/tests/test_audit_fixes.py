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
from tensorquill import evidence_all_ranks as ear
from tensorquill import judge as judge_mod
from tensorquill import manifest as mf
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
