"""The scalar mirror against the real `wandb` and `mlflow` packages, where installed (lanes AK-1
and AK-5).
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill.sink import MemorySink


# ==== Lane AK-1 ===================================================================================
# Lane AK-1: the scalar mirror against the real `wandb` and `mlflow` packages, where installed.
#
# Neither is installed in the project's `.venv` (or in CI), so these skip there and the stand-ins in
# `test_scalar_mirror.py` cover the same behaviour; the owner's `.venv-trackers` has both. W&B runs
# offline (and disabled) in a temporary `WANDB_DIR`, MLflow on a SQLite store in a temporary folder
# (MLflow 3.18 refuses a `file:` store): no network, no API key.


def _open(model):
    return tensorquill.init(model, sink=MemorySink(), run_id="ak1-real", layers=(), grads=False, weights=False,
                            heartbeat_seconds=None, stack_seconds=None)


def _step(model, opt):
    model(torch.ones(2, 4)).sum().backward()
    opt.step()
    opt.zero_grad()


@pytest.mark.parametrize("mode", ["offline", "disabled"])
@pytest.mark.parametrize("tensorquill_first", [False, True])
def test_real_wandb_in_both_orders(tmp_path, monkeypatch, tensorquill_first, mode):
    wandb = pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", mode)
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("WANDB_SILENT", "true")
    original = wandb.Run.__dict__["log"]
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    if tensorquill_first:
        session = _open(model)
        run = wandb.init(project="ak1", mode=mode)
    else:
        run = wandb.init(project="ak1", mode=mode)
        session = _open(model)
    try:
        assert wandb.log({"loss": 0.5, "flag": True}) is None
        run.log({"eval/acc": 0.25}, commit=False)
        _step(model, opt)
    finally:
        run.finish()
        session.close()
    scalars = [r.get("scalars", {}) for r in session._sink.records]
    assert scalars == [{"loss": 0.5, "eval/acc": 0.25}]
    assert wandb.Run.__dict__["log"] is original


def test_real_wandb_finished_and_a_new_run_while_the_session_is_open(tmp_path, monkeypatch):
    wandb = pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("WANDB_SILENT", "true")
    before_init = wandb.log
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    first = wandb.init(project="ak1", mode="offline")
    session = _open(model)
    second = None
    try:
        wandb.log({"a": 1.0})
        first.finish()
        with pytest.raises(wandb.Error):
            wandb.log({"a": 9.0})  # W&B's own pre-init error, unchanged
        second = wandb.init(project="ak1", mode="offline")
        assert wandb.log is not before_init
        wandb.log({"b": 2.0})
        _step(model, opt)
    finally:
        if second is not None:
            second.finish()
        session.close()
    assert [r.get("scalars", {}) for r in session._sink.records] == [{"a": 1.0, "b": 2.0}]


def test_real_mlflow_on_a_local_sqlite_store(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    original = (mlflow.log_metric, mlflow.log_metrics)
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = _open(model)
    try:
        with mlflow.start_run():
            mlflow.log_metric("loss", 0.5)  # MLflow's own step 0 is not TensorQuill's
            mlflow.log_metrics({"eval/acc": 0.25}, step=1000)
            mlflow.tracking.fluent.log_metric("lr", 0.01)  # the defining module's own name
            _step(model, opt)
    finally:
        session.close()
    scalars = [r.get("scalars", {}) for r in session._sink.records]
    assert scalars == [{"loss": 0.5, "eval/acc": 0.25, "lr": 0.01}]
    assert (mlflow.log_metric, mlflow.log_metrics) == original


# ==== Lane AK-5 ===================================================================================
# Lane AK-5: the mirror's precedence on the newest step, against the real `wandb` and `mlflow`.
#
# Skipped where the trackers are not installed (the project's `.venv`, CI); the owner's
# `.venv-trackers` has both. Offline only: W&B in offline mode in a temporary `WANDB_DIR`, MLflow on a
# SQLite store in a temporary folder (MLflow 3.18 refuses a `file:` store).


def _open_every(every: int):
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    session = tensorquill.init(model, sink=MemorySink(), run_id="ak5-real", layers=(), grads=False, weights=False,
                               heartbeat_seconds=None, stack_seconds=None, every=every)
    return session, model, torch.optim.SGD(model.parameters(), lr=0.01)


def _log_and_step(session, model, opt, loss: float) -> None:
    session.log({"train/loss": loss})
    model(torch.ones(2, 4)).sum().backward()
    opt.step()
    opt.zero_grad()


@pytest.mark.parametrize("every", [4, 2])
@pytest.mark.parametrize("explicit_first", [True, False])
def test_real_wandb_late_values(tmp_path, monkeypatch, every, explicit_first):
    wandb = pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("WANDB_SILENT", "true")
    run = wandb.init(project="ak5", mode="offline")
    session, model, opt = _open_every(every)
    try:
        for i in range(2):
            _log_and_step(session, model, opt, float(i))
        with session.phase("eval"):
            if explicit_first:
                session.log({"eval/loss": 1.0})
            wandb.log({"eval/loss": 9.0, "train/loss": 42.0, "eval/acc": 0.5}, step=500)
            if not explicit_first:
                session.log({"eval/loss": 1.0})
    finally:
        run.finish()
        session.close()
    scalars = {r["step"]: r.get("scalars", {}) for r in session._sink.records}
    assert scalars[1] == {"train/loss": 1.0, "eval/loss": 1.0, "eval/acc": 0.5}


@pytest.mark.parametrize("explicit_first", [True, False])
def test_real_mlflow_late_values(tmp_path, monkeypatch, explicit_first):
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    session, model, opt = _open_every(2)
    try:
        with mlflow.start_run():
            for i in range(2):
                _log_and_step(session, model, opt, float(i))
            with session.phase("eval"):
                if explicit_first:
                    session.log({"eval/loss": 1.0})
                mlflow.log_metrics({"eval/loss": 9.0, "train/loss": 42.0}, step=500)
                mlflow.log_metric("eval/acc", 0.5)
                if not explicit_first:
                    session.log({"eval/loss": 1.0})
    finally:
        session.close()
    scalars = {r["step"]: r.get("scalars", {}) for r in session._sink.records}
    assert scalars[1] == {"train/loss": 1.0, "eval/loss": 1.0, "eval/acc": 0.5}


# ==== Across threads ===============================================================================
# The real trackers called on another thread than the user's `session.log`, in the two orders that let the user's
# call land between the mirror's choice and its write (`test_scalar_mirror_threads.py`, which runs every order against
# the stand-ins). Offline as above. On 2fb75ebc the record held the tracker's value.


@pytest.mark.parametrize("order", [("Ma", "Ua", "Ub", "Mb"), ("Ua", "Ma", "Ub", "Mb")], ids=["Ma-Ua-Ub-Mb", "Ua-Ma-Ub-Mb"])
@pytest.mark.parametrize("tracker", ["wandb", "mlflow"])
def test_real_trackers_on_another_thread_never_replace_an_explicit_value(tmp_path, monkeypatch, tracker, order):
    from test_scalar_mirror_threads import _by_step, _pending_seam, _race, _step

    from tensorquill import capture

    monkeypatch.setattr(capture, "SCALARS_LOCK_SECONDS", 60.0, raising=False)
    if tracker == "wandb":
        wandb = pytest.importorskip("wandb")
        monkeypatch.setenv("WANDB_MODE", "offline")
        monkeypatch.setenv("WANDB_DIR", str(tmp_path))
        monkeypatch.setenv("WANDB_SILENT", "true")
        run = wandb.init(project="threads", mode="offline")
        mirror_call, finish = (lambda: wandb.log({"k": 0.9})), run.finish
    else:
        mlflow = pytest.importorskip("mlflow")
        uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
        monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
        mlflow.set_tracking_uri(uri)
        mlflow.start_run()
        mirror_call, finish = (lambda: mlflow.log_metric("k", 0.9)), mlflow.end_run
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = tensorquill.init(model, sink=MemorySink(), run_id="threads-real", layers=(), grads=False,
                               weights=False, heartbeat_seconds=None, stack_seconds=None, mirror_scalars=True)
    try:
        _step(model, opt)
        _race(session, _pending_seam(session), order, mirror_call, lambda: session.log({"k": 0.2}))
        _step(model, opt)
    finally:
        session.close()
        finish()
    assert _by_step(session)[1]["k"] == 0.2
