"""How `update_readers=` reaches a session (lane update-readers, Dec 14, 2026): taken and ignored when capture is
off, a reader given for a type used for that type's subclasses that leave the step alone and refused by name for one that
changes it, an AdamW subclass that declares its own reader read by it, and nothing of the extension looked up with
`updates=False`. The contract's rows are held in `test_update_readers_contract.py`.
"""

from __future__ import annotations

import math
import threading

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture_updates as cu
from tensorquill import environment
from tensorquill.capture import Session


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 3), nn.Tanh(), nn.Linear(3, 1))


NAMES = ["0.weight", "0.bias", "2.weight", "2.bias"]


class Plain(torch.optim.Optimizer):
    def __init__(self, params, lr=0.1):
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.add_(p.grad, alpha=-group["lr"])


class Inherits(Plain):
    pass


class Steps(Plain):
    @torch.no_grad()
    def step(self, closure=None):
        return super().step(closure)


def grad_rms(optimizer):
    return {p: p.grad.norm() * (group["lr"] / math.sqrt(p.numel()))
            for group in optimizer.param_groups for p in group["params"] if p.grad is not None}


def _run(make, readers=None, steps=2, **init):
    model = _model()
    opt = make(model.parameters())
    sink = tensorquill.MemorySink()
    extra = {} if readers is None else {"update_readers": readers(opt)}
    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(), **init, **extra):
        for _ in range(steps):
            opt.zero_grad()
            model(torch.randn(8, 4)).pow(2).mean().backward()
            opt.step()
    return sink.records


@pytest.mark.parametrize("how", ["enabled=False", "variable"])
def test_a_disabled_init_takes_update_readers_and_ignores_them(how, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    if how == "variable":
        monkeypatch.setenv("TENSORQUILL_DISABLED", "1")
    model = _model()
    calls = []
    opt = Plain(model.parameters())
    session = tensorquill.init(model, updates=True, update_readers={"not even checked": lambda o: calls.append(o)},
                               **({"enabled": False} if how == "enabled=False" else {}))
    assert type(session).__name__ == "DisabledSession"
    opt.zero_grad()
    model(torch.randn(8, 4)).sum().backward()
    opt.step()
    session.record_updates(opt)
    session.close()
    assert calls == [] and not list(tmp_path.iterdir())


def test_a_type_reader_reads_a_subclass_that_leaves_the_step_alone():
    records = _run(Inherits, readers=lambda opt: {Plain: grad_rms})
    assert all(list(r["update_rms"]) == NAMES for r in records)


def test_a_type_reader_is_not_used_for_a_subclass_that_changes_the_step():
    records = _run(Steps, readers=lambda opt: {Plain: grad_rms})
    assert all("update_rms" not in r for r in records)
    assert records[0]["update_not_read"] == {
        "Steps": "Steps changes the step of Plain, whose reader was given: give a reader for Steps itself"}


def test_an_instance_reader_beats_a_type_reader():
    used = []

    def mine(optimizer):
        used.append("instance")
        return grad_rms(optimizer)

    def theirs(optimizer):
        used.append("type")
        return grad_rms(optimizer)

    _run(Plain, readers=lambda opt: {opt: mine, Plain: theirs})
    assert used == ["instance", "instance"]


def test_an_adamw_subclass_that_declares_a_reader_is_read_by_it():
    """Precedence 3 before 4: the optimizer's own method is used before Adam's reading."""
    given = []

    class Declared(torch.optim.AdamW):
        def tensorquill_updates(self):
            given.append(1)
            return {p: torch.zeros(()) for group in self.param_groups for p in group["params"]}

    records = _run(lambda p: Declared(p, lr=1e-2))
    assert len(given) == 2 and all(r["update_rms"] == dict.fromkeys(NAMES, 0.0) for r in records)


def test_two_unrelated_registered_types_are_refused_in_a_run():
    class A(Plain):
        pass

    class B(Plain):
        pass

    class AB(A, B):
        pass

    records = _run(AB, readers=lambda opt: {A: grad_rms, B: grad_rms})
    assert all("update_rms" not in r for r in records)
    assert "AB is an instance of A, B, each given a reader in update_readers" in records[0]["update_not_read"]["AB"]


def test_a_reader_for_adam_replaces_adams_own_reading():
    records = _run(lambda p: torch.optim.AdamW(p, lr=1e-2), readers=lambda opt: {torch.optim.AdamW: lambda o: {
        p: torch.full((), 0.5) for group in o.param_groups for p in group["params"]}})
    assert all(r["update_rms"] == dict.fromkeys(NAMES, 0.5) for r in records)


def test_update_readers_are_checked_before_anything_is_opened(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="keys must be torch.optim.Optimizer instances or subclasses"):
        tensorquill.init(_model(), run_id="x", updates=True, update_readers={"Plain": grad_rms})
    assert not list(tmp_path.iterdir())


def _hooks(model: nn.Module) -> int:
    return sum(len(getattr(m, kind)) for m in model.modules()
               for kind in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"))


@pytest.mark.parametrize("capture", ["on", "enabled=False", "variable"])
def test_the_old_name_is_refused_by_init_and_session_as_an_invented_option_is(capture, tmp_path, monkeypatch):
    """`update_adapters=` is no second name of `update_readers=`: `init`, with capture on or off, and `Session` refuse
    it as they refuse a name no option has, with the same exception and the same message up to the name, before any
    file, thread or hook exists."""
    monkeypatch.chdir(tmp_path)
    if capture == "variable":
        monkeypatch.setenv(environment.DISABLED_ENV, "1")
    off = {"enabled": False} if capture == "enabled=False" else {}
    model = _model()
    threads = set(threading.enumerate())
    said = {}
    for name in ("update_adapters", "made_up_option"):
        given = {name: {Plain: grad_rms}}
        for entry, call in (("init", lambda: tensorquill.init(model, run_id="old", updates=True, **off, **given)),
                            ("Session", lambda: Session(model, **given))):
            with pytest.raises(TypeError) as raised:
                call()
            text = str(raised.value)
            assert f"'{name}'" in text
            said[entry, name] = (type(raised.value), text.partition(f"'{name}'")[0])
    assert said["init", "update_adapters"] == said["init", "made_up_option"]
    assert said["Session", "update_adapters"] == said["Session", "made_up_option"]
    assert not list(tmp_path.iterdir())
    assert not set(threading.enumerate()) - threads and _hooks(model) == 0
