"""Capture turned off: `init(model, enabled=False)` or `TENSORQUILL_DISABLED` gives a `DisabledSession`.

It has every public method and attribute of `Session`, with the same arguments, and does nothing: no hook
on the model or the optimizers, no file, no thread, no stream. An explicit `enabled=` wins over the
variable. The adapters' own tests (test_lightning.py, test_huggingface.py, test_accelerator.py) take it
through each framework.
"""

from __future__ import annotations

import inspect
import os
import threading
import warnings

import pytest
import torch
from torch import nn

import tensorquill
from _said import nothing_said
from tensorquill import capture, environment
from tensorquill.capture import Session
from tensorquill.disabled import DisabledSession


def _public(cls):
    return {name for name in dir(cls) if not name.startswith("_")} | {"__enter__", "__exit__"}


def _parameters(function):
    return [(p.name, p.kind, p.default) for p in inspect.signature(function).parameters.values()]


@pytest.fixture
def quiet_env(monkeypatch):
    monkeypatch.delenv(environment.DISABLED_ENV, raising=False)
    return monkeypatch


def test_the_disabled_session_has_every_public_method_of_the_session_with_the_same_arguments():
    missing = sorted(_public(Session) - _public(DisabledSession))
    assert missing == [], f"Session has public names DisabledSession lacks: {missing}"
    for name in sorted(_public(Session)):
        real, off = inspect.getattr_static(Session, name), inspect.getattr_static(DisabledSession, name)
        assert type(real) is type(off), name  # a property stays a property, a static method a static method
        if callable(getattr(Session, name)):
            assert _parameters(getattr(Session, name)) == _parameters(getattr(DisabledSession, name)), name


def test_the_disabled_session_has_every_public_attribute_a_real_session_holds(tmp_path, quiet_env):
    quiet_env.chdir(tmp_path)
    model = nn.Linear(4, 2)
    real = tensorquill.init(model, sink=tensorquill.MemorySink())
    try:
        held = {name for name in vars(real) if not name.startswith("_")}
    finally:
        real.close()
    off = tensorquill.init(nn.Linear(4, 2), enabled=False)
    missing = sorted(held - set(vars(off)))
    assert missing == [], f"a real session holds public attributes DisabledSession lacks: {missing}"


def _hooks(model):
    return [(name, dict(m._forward_hooks), dict(m._forward_pre_hooks), dict(m._backward_hooks))
            for name, m in model.named_modules()]


def _global_hooks():
    from torch.optim import optimizer as opt

    return (dict(opt._global_optimizer_pre_hooks), dict(opt._global_optimizer_post_hooks),
            torch.nn.utils.clip_grad_norm_)


def test_a_disabled_session_puts_no_hook_makes_no_file_and_starts_no_thread(tmp_path, quiet_env):
    quiet_env.chdir(tmp_path)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    hooks, global_hooks = _hooks(model), _global_hooks()
    threads, open_sessions = set(threading.enumerate()), set(capture._open_sessions)
    loader = torch.utils.data.DataLoader(torch.randn(16, 4), batch_size=4)
    with nothing_said():
        with tensorquill.init(model, enabled=False, capture="full", data_wait=True, system=True,
                              endpoint="grpc://127.0.0.1:1") as session:
            assert isinstance(session, DisabledSession)
            assert _hooks(model) == hooks and _global_hooks() == global_hooks
            for step, batch in enumerate(session.watch_loader(loader)):
                with session.phase("train"):
                    loss = model(batch).pow(2).mean()
                optimizer.zero_grad()
                loss.backward()
                session.record_grads()
                session.record_grad_norm(1.0)
                session.log({"loss": loss}, step=None, extra=1.0)
                session.log(loss=loss.detach())
                optimizer.step()
                session.step(step=step, lr=0.01, skipped=False)
                session.record_updates(optimizer)
            assert list(session.time_data([1, 2])) == [1, 2]
            session.data([0, 1], epoch=0)
            session.checkpoint({"model": model.state_dict()}, event="save")
            session.checkpoint_files(tmp_path, event="load")
            session.record_replica_spread()
            session.set_phase("eval")
            session.tick()
            session.watch_loaders()
            session.flush()
        session.close(_exception=None, _seconds=1.0)
    assert _hooks(model) == hooks and _global_hooks() == global_hooks
    assert set(threading.enumerate()) <= threads and set(capture._open_sessions) == open_sessions
    assert os.listdir(tmp_path) == []
    assert session.run.run_id is None and session.run.source == "disabled" and session.run.rank == 0
    assert session.attempt is None and session.manifest is None and session.writer_error is None
    assert session.device == torch.device("cpu")


def test_an_exception_inside_with_comes_out_unchanged(quiet_env):
    with pytest.raises(KeyError, match="mine"):
        with tensorquill.init(nn.Linear(2, 2), enabled=False):
            raise KeyError("mine")


def test_the_disabled_session_rank_is_the_launchers(quiet_env):
    quiet_env.setenv("RANK", "3")
    quiet_env.setenv("WORLD_SIZE", "4")
    for name in ("SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK"):
        quiet_env.delenv(name, raising=False)
    assert tensorquill.init(nn.Linear(2, 2), enabled=False).run.rank == 3


@pytest.mark.parametrize("value", ["1", "true", "TRUE", " yes ", "on"])
def test_a_true_variable_turns_capture_off(value, tmp_path, quiet_env):
    quiet_env.chdir(tmp_path)
    quiet_env.setenv(environment.DISABLED_ENV, value)
    assert isinstance(tensorquill.init(nn.Linear(2, 2)), DisabledSession)
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("value", ["0", "false", "no", "off", ""])
def test_a_false_or_empty_variable_leaves_capture_on(value, tmp_path, quiet_env):
    quiet_env.chdir(tmp_path)
    quiet_env.setenv(environment.DISABLED_ENV, value)
    session = tensorquill.init(nn.Linear(2, 2), sink=tensorquill.MemorySink())
    try:
        assert isinstance(session, Session)
    finally:
        session.close()


def test_an_explicit_argument_wins_over_the_variable(tmp_path, quiet_env):
    quiet_env.chdir(tmp_path)
    quiet_env.setenv(environment.DISABLED_ENV, "1")
    session = tensorquill.init(nn.Linear(2, 2), sink=tensorquill.MemorySink(), enabled=True)
    try:
        assert isinstance(session, Session)
    finally:
        session.close()
    quiet_env.setenv(environment.DISABLED_ENV, "0")
    assert isinstance(tensorquill.init(nn.Linear(2, 2), enabled=False), DisabledSession)


def test_a_variable_neither_true_nor_false_is_said_once_and_capture_stays_on(tmp_path, quiet_env):
    quiet_env.chdir(tmp_path)
    quiet_env.setenv(environment.DISABLED_ENV, "maybe-not")
    quiet_env.setattr(environment, "_said_values", set())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sessions = [tensorquill.init(nn.Linear(2, 2), sink=tensorquill.MemorySink()) for _ in range(2)]
    for session in sessions:
        assert isinstance(session, Session)
        session.close()
    said = [w for w in caught if environment.DISABLED_ENV in str(w.message)]
    assert len(said) == 1 and "'maybe-not'" in str(said[0].message) and "read as not set" in str(said[0].message)
    assert said[0].filename == __file__  # at the line that called init


@pytest.mark.parametrize("value", ["no", 0, 1, "False"])
def test_enabled_takes_true_false_or_none_only(value, quiet_env):
    with pytest.raises(ValueError, match="enabled must be True, False or None"):
        tensorquill.init(nn.Linear(2, 2), enabled=value)


def test_no_other_option_is_checked_when_capture_is_off(quiet_env):
    # Off is off: an option init would refuse is not read. A name init does not take still raises.
    session = tensorquill.init(nn.Linear(2, 2), enabled=False, every=0, capture="nonsense", routers="bad")
    assert isinstance(session, DisabledSession) and session.every == 0
    with pytest.raises(TypeError):
        tensorquill.init(nn.Linear(2, 2), enabled=False, not_an_option=1)
