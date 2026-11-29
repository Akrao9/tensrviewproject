"""The Rerun export of evidence (`evidence.export_rerun`, with Rerun replaced by a recorder): the expert-load
table from the first step, a failed export that lets go of the recording, escaped names, and one entity
for each logged name.
"""

from __future__ import annotations

import sys
from unittest import mock

import pytest

import tensorquill
from tensorquill import evidence
from tensorquill import evidence as ev


# --------------------------------------------------------------------------------------------------
# Lane V3 (wave V): the evidence core's open rows, each held by a test that failed before its fix.
#
# - DET-14: the Rerun export had no expert-load table at the first step, and did not let go of
#   the recording when it failed.
#
# Most tests need neither `pyarrow` nor the server binary; those that run the Rust detectors are
# skipped without them.
# --------------------------------------------------------------------------------------------------


try:
    import pyarrow  # noqa: F401

    HAVE_ARROW = True
except ImportError:
    HAVE_ARROW = False


def moe_records(steps: int = 120) -> list[dict]:
    """One router that collapses at step 60: `moe_imbalance` and `starved_experts` at the defaults."""
    out = []
    for s in range(steps):
        counts = [30, 30, 30, 30] if s < 60 else [118, 1, 1, 0]
        out.append({"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": s, "ts": float(s),
                    "grad_norm": 1.0, "grad_norms": {"w": 1.0}, "moe": {"router": counts},
                    "moe_top_k": {"router": 1}})
    return out


# --- DET-14: the Rerun export ---------------------------------------------------------------------


def _rerun_evidence(steps: int) -> dict:
    return tensorquill.build_evidence(moe_records(steps), detectors="python")


def test_det14_the_expert_load_table_is_logged_from_the_first_step(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("rerun")
    tabled: list[int] = []
    table = ev.expert_load_table
    monkeypatch.setattr(ev, "expert_load_table", lambda e, step, layer: tabled.append(step) or table(e, step, layer))
    ev.export_rerun(_rerun_evidence(3), tmp_path / "three.rrd")
    assert tabled == [0, 1, 2]
    tabled.clear()
    ev.export_rerun(_rerun_evidence(1), tmp_path / "one.rrd")
    assert tabled == [0]  # a one-step recording has its table too


def test_det14_a_failed_export_lets_go_of_the_recording(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    rr = pytest.importorskip("rerun")
    let_go: list[bool] = []
    disconnect = rr.disconnect
    monkeypatch.setattr(rr, "disconnect", lambda *a, **k: let_go.append(True) or disconnect(*a, **k))
    with pytest.raises(KeyError):
        ev.export_rerun(_rerun_evidence(3), tmp_path / "bad.rrd", records=[{"no": "step"}])
    assert let_go == [True]


def test_det14_a_layer_name_with_a_path_character_is_escaped(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    rr = pytest.importorskip("rerun")
    logged: list[str] = []
    log = rr.log
    monkeypatch.setattr(rr, "log", lambda entity, *a, **k: logged.append(entity) or log(entity, *a, **k))
    records = [{"run_id": "r", "rank": 0, "step": 0, "layers": {"blocks/a b": {"abs_max": 1.0}}}]
    ev.export_rerun(_rerun_evidence(1), tmp_path / "esc.rrd", records=records)
    want = f"/layers/{rr.escape_entity_path_part('blocks/a b')}/{rr.escape_entity_path_part('abs_max')}"
    assert want in logged


# --------------------------------------------------------------------------------------------------
# Lane X3 (wave X): the evidence core's open parts, each held by a test that failed before its fix.
#
# - DET-14, open part: at a run's first step the expert-load table compared the step with itself.
#
# None needs `pyarrow` or the server binary.
# --------------------------------------------------------------------------------------------------


# --- DET-14: the expert-load table at a run's first step ---------------------------------------


def _moe(steps: list[list[int]]) -> dict:
    return tensorquill.build_evidence([{"run_id": "t", "step": s, "moe": {"router": counts}}
                                       for s, counts in enumerate(steps)], detectors="python")


def test_det14_the_first_step_is_not_compared_with_itself():
    evidence = _moe([[10, 30, 60, 0], [25, 25, 25, 25]])
    lines = ev.expert_load_table(evidence, 0, 1).splitlines()
    assert lines[0] == "**Layer 01 expert load** · step 0 (no earlier step to compare with)"
    rows = lines[4:]
    assert len(rows) == 4 and all("| n/a |" in row for row in rows)  # no delta, never +0.00
    assert "+0.00" not in "\n".join(lines)
    # Sorted by load, largest first.
    assert [row.split(" | ")[0] for row in rows] == ["| #003", "| #002", "| #001", "| #004"]
    # The next step is compared with the first, as before.
    second = ev.expert_load_table(evidence, 1, 1).splitlines()
    assert second[0] == "**Layer 01 expert load** · step 1 vs. 0"
    assert "| #001 | 25.00% | +15.00 |" in "\n".join(second)


def test_det14_a_one_step_run_has_its_table_without_a_comparison():
    lines = ev.expert_load_table(_moe([[5, 5]]), 0, 1).splitlines()
    assert lines[0].endswith("(no earlier step to compare with)")
    assert all("| n/a |" in row for row in lines[4:])


# --------------------------------------------------------------------------------------------------
# Wave AO, lane AO-5: findings on `evidence.py` at the wave AL candidate.
#
# Each section is one finding: the test that showed it first, then the pins beside the fix. The
# records are written here, by hand, as `JsonlSink` writes them; none comes from a golden fixture.
#
# Needs nothing beyond the SDK and pytest, except where a test says so: the Rerun export tests
# replace Rerun with a recorder and need NumPy, and the tests that compare the two engines need
# pyarrow and a `tensorquill-server` binary (`TENSORQUILL_SERVER_BIN`); each skips on its own.
# --------------------------------------------------------------------------------------------------


def _step(attempt: int, step: int, **more) -> dict:
    return {"schema_version": 1, "run_id": "r", "rank": 0, "attempt": attempt, "step": step, **more}


def _point(attempt: int, step: int, seq: int, **scalars) -> dict:
    return {"schema_version": 2, "record": "scalars", "run_id": "r", "rank": 0, "attempt": attempt, "step": step,
            "seq": seq, "scalars": scalars}


def _rerun_recorder(monkeypatch) -> list[tuple[int | None, str, object]]:
    """Rerun replaced by a recorder of `(step, entity, value)` for each `rr.log`; the entity path
    escaping is Rerun's own rule for the characters these tests use (a `/` in a part is `\\/`)."""
    pytest.importorskip("numpy")
    logged: list[tuple[int | None, str, object]] = []
    now: list[int | None] = [None]
    rr = mock.MagicMock(name="rerun")
    rr.escape_entity_path_part.side_effect = lambda part: part.replace("\\", "\\\\").replace("/", "\\/")
    rr.set_time.side_effect = lambda _timeline, sequence: now.__setitem__(0, sequence)
    rr.Scalars.side_effect = lambda value: ("scalars", value)
    rr.log.side_effect = lambda entity, value, **_: logged.append((now[0], entity, value))
    blueprint = mock.MagicMock(name="rerun.blueprint")
    rr.blueprint = blueprint
    monkeypatch.setitem(sys.modules, "rerun", rr)
    monkeypatch.setitem(sys.modules, "rerun.blueprint", blueprint)
    return logged


# ---- BUG-28, the export half: one entity per logged name ------------------------------------------
#
# Capture takes any non-empty string as a scalar's name. The export split it on "/" and dropped the
# empty parts, so "loss" and "/loss" (and "a/b" and "a//b") were one `/logged/...` entity, with two
# points at one step and one series in the blueprint.

def _logged(logged: list) -> dict[str, list[tuple[int, float]]]:
    found: dict[str, list[tuple[int, float]]] = {}
    for step, entity, value in logged:
        if entity.startswith("/logged/"):
            found.setdefault(entity, []).append((step, value[1]))
    return found


def test_bug28_names_with_empty_parts_get_their_own_entities(tmp_path, monkeypatch):
    logged = _rerun_recorder(monkeypatch)
    records = [_step(1, 0, scalars={"loss": 1.0, "a/b": 3.0, "a//b": 4.0, "loss/": 5.0}), _point(1, 0, 0, **{"/loss": 9.0})]
    evidence.export_rerun(evidence.build_evidence(records[:1], detectors="python"), tmp_path / "r.rrd", records=records)
    by_entity = _logged(logged)
    assert len(by_entity) == 5 and all(len(points) == 1 for points in by_entity.values())
    assert by_entity["/logged/loss"] == [(0, 1.0)]  # a scalar-only "/loss" at step 0 does not stand over "loss"
    assert by_entity["/logged/a/b"] == [(0, 3.0)]
    assert sorted(v for points in by_entity.values() for _, v in points) == [1.0, 3.0, 4.0, 5.0, 9.0]


def test_bug28_pin_a_name_without_empty_parts_keeps_its_path(tmp_path, monkeypatch):
    logged = _rerun_recorder(monkeypatch)
    records = [_step(1, 0, scalars={"train/loss": 1.0, "eval loss": 2.0}), _point(1, 1, 0, **{"train/loss": 0.5})]
    evidence.export_rerun(evidence.build_evidence(records[:1], detectors="python"), tmp_path / "r.rrd", records=records)
    assert _logged(logged) == {"/logged/train/loss": [(0, 1.0), (1, 0.5)], "/logged/eval loss": [(0, 2.0)]}


def test_bug28_the_real_rerun_keeps_them_apart(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("rerun")
    chunk = pytest.importorskip("rerun.chunk")
    records = [_step(1, 0, scalars={"loss": 1.0}), _point(1, 0, 0, **{"/loss": 9.0, "a//b": 4.0})]
    out = evidence.export_rerun(evidence.build_evidence(records[:1], detectors="python"), tmp_path / "r.rrd", records=records)
    entities = {str(c.entity_path) for c in chunk.RrdReader(out).store().stream().filter(is_static=False).to_chunks()}
    assert {e for e in entities if e.startswith("/logged/")} == {"/logged/loss", "/logged/\\/loss", "/logged/a\\/\\/b"}
