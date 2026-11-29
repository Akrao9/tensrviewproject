"""A tracker's mirrored integer beside an explicit `session.log` of the same key (`mirror.py`): the
explicit value is kept, and a mirrored integer is written as a plain integer (BUG-18).
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import datawait
from tensorquill.sink import MemorySink


# --------------------------------------------------------------------------------------------------
# Wave AO, lane AO-8: the helpers (`datawait.py`, `mirror.py`, `collectives.py`, `data.py`).
#
# Each section holds the test that showed one finding on the candidate and the tests that pin what
# the fix must leave as it was. Optional packages (NumPy, wandb, mlflow, PyTorch's Flight Recorder
# analyzer) are asked for test by test, so the file runs on an interpreter with PyTorch alone.
# --------------------------------------------------------------------------------------------------


def _model():
    torch.manual_seed(0)
    return nn.Linear(1, 1)


def _open(model, **kwargs):
    sink = MemorySink()
    options = dict(sink=sink, run_id="ao8", layers=(), grads=False, weights=False, heartbeat_seconds=None,
                   stack_seconds=None)
    options.update(kwargs)
    return tensorquill.init(model, **options), sink


@pytest.fixture(autouse=True)
def _no_session_left_watching():
    yield
    for session in list(datawait._watching):
        datawait.unwatch(session)


# ---- BUG-18: a tracker's mirrored integer and an explicit `session.log` of the same integer -------
#
# Stand-ins for W&B and MLflow carry only the names the mirror wraps (`wandb.log(data)`,
# `mlflow.log_metric(key, value)`), each passing the caller's own objects, as the real ones do
# (`wandb/sdk/wandb_run.py` `Run.log`, `mlflow/tracking/fluent.py` `log_metric`). The real packages
# follow, where installed, offline.


def _stand_in_trackers(monkeypatch):
    import sys
    import types

    wandb = types.ModuleType("wandb")
    wandb.log = lambda data, step=None, commit=None: None
    mlflow = types.ModuleType("mlflow")
    mlflow.log_metric = lambda key, value, step=None, **kwargs: None
    mlflow.log_metrics = lambda metrics, step=None, **kwargs: None
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    return wandb, mlflow


def _step_once(model, session):
    model(torch.ones(1, 1)).sum().backward()
    session.step()


_SHARED = int("500")  # one object, beyond the integers CPython keeps one of each


@pytest.mark.parametrize("value", [1, 0, -3, 256, _SHARED, 1.0], ids=["1", "0", "-3", "256", "500-shared", "1.0"])
def test_an_explicit_integer_is_kept_when_the_tracker_logs_the_key_again(monkeypatch, value):
    wandb, _ = _stand_in_trackers(monkeypatch)
    model = _model()
    session, sink = _open(model, auto_step=False, mirror_scalars=True)
    with session:
        wandb.log({"k": value})
        session.log({"k": value})
        wandb.log({"k": 999})
        _step_once(model, session)
    assert [r["scalars"] for r in sink.records] == [{"k": value}]


@pytest.mark.parametrize("value", [1, _SHARED, 1.0], ids=["1", "500-shared", "1.0"])
def test_under_eval_an_explicit_integer_on_the_newest_step_is_kept(monkeypatch, value):
    wandb, _ = _stand_in_trackers(monkeypatch)
    model = _model()
    session, sink = _open(model, auto_step=False, mirror_scalars=True)
    with session:
        _step_once(model, session)
        with session.phase("eval"):
            wandb.log({"eval/k": value})
            session.log({"eval/k": value})
            wandb.log({"eval/k": 999})
    assert [r.get("scalars") for r in sink.records] == [{"eval/k": value}]


def test_an_explicit_integer_after_the_step_ended_beats_the_mirror_s_carried_value(monkeypatch):
    wandb, _ = _stand_in_trackers(monkeypatch)
    model = _model()
    session, sink = _open(model, auto_step=False, mirror_scalars=True)
    with session:
        wandb.log({"k": 1})  # the mirror's, on the step in progress
        _step_once(model, session)
        with session.phase("eval"):
            session.log({"k": 1})  # explicit, on the step that just ended
            wandb.log({"k": 999})
    assert [r["scalars"] for r in sink.records] == [{"k": 1}]


def test_mlflow_log_metric_does_not_replace_an_explicit_integer(monkeypatch):
    _, mlflow = _stand_in_trackers(monkeypatch)
    model = _model()
    session, sink = _open(model, auto_step=False, mirror_scalars=True)
    with session:
        mlflow.log_metric("epoch", 3)
        session.log({"epoch": 3})
        mlflow.log_metric("epoch", 4)
        mlflow.log_metrics({"epoch": 5})
        _step_once(model, session)
    assert [r["scalars"] for r in sink.records] == [{"epoch": 3}]


@pytest.mark.parametrize("mode", ["offline", "disabled"])
def test_real_wandb_does_not_replace_an_explicit_integer(tmp_path, monkeypatch, mode):
    wandb = pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", mode)
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("WANDB_SILENT", "true")
    run = wandb.init(project="ao8", mode=mode, dir=str(tmp_path))
    model = _model()
    session, sink = _open(model, auto_step=False, mirror_scalars=True)
    try:
        run.log({"k": 1, "f": 1.0}, commit=False)
        session.log({"k": 1, "f": 1.0})
        wandb.log({"k": 2, "f": 2.0})
        _step_once(model, session)
    finally:
        session.close()
        run.finish()
    assert [r["scalars"] for r in sink.records] == [{"k": 1, "f": 1.0}]


def test_real_mlflow_does_not_replace_an_explicit_integer(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    model = _model()
    session, sink = _open(model, auto_step=False, mirror_scalars=True)
    try:
        with mlflow.start_run():
            mlflow.log_metric("epoch", 3)
            session.log({"epoch": 3})
            mlflow.log_metric("epoch", 4)
            _step_once(model, session)
    finally:
        session.close()
    assert [r["scalars"] for r in sink.records] == [{"epoch": 3}]


# Pinned beside the fix: what the mirror did and still does.


def test_a_key_only_the_tracker_logged_keeps_its_last_value(monkeypatch):
    wandb, _ = _stand_in_trackers(monkeypatch)
    model = _model()
    session, sink = _open(model, auto_step=False, mirror_scalars=True)
    with session:
        wandb.log({"k": 1, "n": 7})
        wandb.log({"k": 2})
        _step_once(model, session)
        wandb.log({"k": 1})  # the mirror's, on the next step in progress
        _step_once(model, session)
        wandb.log({"k": 3})
        _step_once(model, session)
        with session.phase("eval"):
            wandb.log({"k": 4})  # the mirror's own value from the step: replaced, as before
    assert [r["scalars"] for r in sink.records] == [{"k": 2, "n": 7}, {"k": 1}, {"k": 4}]


def test_a_mirrored_integer_is_written_as_a_plain_integer(monkeypatch, tmp_path):
    import json

    from tensorquill.sink import JsonlSink

    wandb, _ = _stand_in_trackers(monkeypatch)
    model = _model()
    path = tmp_path / "run.jsonl"
    session, _ = _open(model, auto_step=False, mirror_scalars=True, sink=JsonlSink(path))
    with session:
        wandb.log({"k": 1, "big": 2**40, "f": 0.5})
        _step_once(model, session)
    [line] = [json.loads(text) for text in path.read_text().splitlines() if '"scalars"' in text]
    assert line["scalars"] == {"k": 1, "big": 2**40, "f": 0.5}
    assert '"k":1,' in path.read_text() and '"big":1099511627776,' in path.read_text()


def _mirrored_then_explicit_records(monkeypatch, **options):
    wandb, _ = _stand_in_trackers(monkeypatch)
    model = _model()
    session, sink = _open(model, auto_step=False, mirror_scalars=True, **options)
    with pytest.warns(RuntimeWarning, match="left out the scalar 'k'"), session:
        for step in range(5):
            wandb.log({"k": step % 2, "only_mirrored": 7})
            if step == 3:
                session.log({"k": step % 2})
                wandb.log({"k": 9})
            _step_once(model, session)
            if step == 2:
                # With every=3 the third step is kept back when the ring fills, its row copied to the
                # CPU: the mirror's integers there are still its own, an explicit one is kept.
                with session.phase("eval"):
                    wandb.log({"only_mirrored": 8})
                    session.log({"k": 1})
                    wandb.log({"k": 9})
        session.flush()
        wandb.log({"k": 5})  # no step in memory: left out
    return sink.records


def test_the_mirror_s_integers_through_held_steps_a_flush_and_the_eval_phase(monkeypatch):
    records = _mirrored_then_explicit_records(monkeypatch, every=3)
    assert [r["scalars"] for r in records] == [
        {"k": 0, "only_mirrored": 7}, {"k": 1, "only_mirrored": 7}, {"k": 1, "only_mirrored": 8},
        {"k": 1, "only_mirrored": 7}, {"k": 0, "only_mirrored": 7},
    ]


def test_the_mirror_s_integers_make_the_same_arrow_row_as_plain_integers(monkeypatch):
    pytest.importorskip("pyarrow")
    from tensorquill.flight import records_to_batch

    records = _mirrored_then_explicit_records(monkeypatch)
    plain = [{**r, "scalars": {k: (int(v) if isinstance(v, int) else v) for k, v in r["scalars"].items()}}
             for r in records]
    assert any(type(v) is not int and isinstance(v, int) for r in records for v in r["scalars"].values())
    assert records_to_batch(records).equals(records_to_batch(plain))


@pytest.mark.parametrize("fullgraph", [False, True])
def test_a_compiled_step_that_logs_beside_the_mirror_records_each_value_and_compiles_once(monkeypatch, fullgraph):
    """`session.log` traced inside a compiled step updates the dictionary the mirror's integers sit
    in; the values are those logged and the function is not compiled again at every step."""
    wandb, _ = _stand_in_trackers(monkeypatch)
    torch._dynamo.reset()
    model = _model()
    session, sink = _open(model, auto_step=False, mirror_scalars=True)
    compiled = []

    def count(gm, inputs):
        compiled.append(gm)
        return gm.forward

    @torch.compile(backend=count, fullgraph=fullgraph)
    def train_step(x):
        loss = model(x).sum()
        session.log({"loss": loss, "k": 1})
        return loss

    warmed = None
    with session:
        for step in range(12):
            wandb.log({"k": 1, "epoch": step % 3})
            train_step(torch.full((1, 1), float(step))).backward()
            wandb.log({"k": 9})
            session.step()
            if step == 3:
                warmed = len(compiled)
    torch._dynamo.reset()
    scalars = [r["scalars"] for r in sink.records]
    assert [s["k"] for s in scalars] == [1] * 12
    assert [s["epoch"] for s in scalars] == [0, 1, 2] * 4
    assert len(compiled) == warmed  # nothing compiled again after the first steps
