"""Updates and gradients when one record spans multiple optimizer calls."""
import gc
import weakref

import pytest
import torch
from torch import nn

import tensorquill as tq


class Provider(torch.optim.SGD):
    def tensorquill_updates(self):
        return {p: p.grad.detach().abs().mean() * g["lr"] for g in self.param_groups
                for p in g["params"] if p.grad is not None}


@pytest.mark.parametrize("mode", ["manual", "explicit_end", "follower"])
def test_first_provider_shares_the_adam_row(mode):
    model = nn.Linear(2, 1, bias=False)
    adam = torch.optim.AdamW(model.parameters())
    other = Provider(model.parameters(), lr=0.1)
    sink = tq.MemorySink()
    options = dict(auto_step=mode != "manual")
    if mode == "explicit_end":
        options["ends_step"] = other
    with tq.init(model, sink=sink, updates=True, layers=(), weights=False, **options) as session:
        model.weight.grad = torch.ones_like(model.weight)
        adam.step()
        if mode == "manual":
            session.record_updates(adam)
        other.step()
        if mode == "manual":
            session.record_updates(other)
            session.step()
    assert len(sink.records) == 1
    assert "update_rms" not in sink.records[0]
    assert "two optimizers" in str(sink.records[0]["update_not_read"])


def test_no_fabricated_record_for_reason_after_last_flush():
    model = nn.Linear(2, 1, bias=False)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sink = tq.MemorySink()
    session = tq.init(model, auto_step=False, sink=sink, updates=True, layers=(), weights=False,
                      update_adapters={opt: lambda opt: {model.weight: "probe unavailable"}})
    session.step()
    session.flush()
    session.record_updates(opt)
    with pytest.warns(RuntimeWarning, match="probe unavailable"):
        session.close()
    assert len(sink.records) == 1
    assert "update_not_read" not in sink.records[0] or "probe unavailable" not in str(sink.records[0])


def test_repeated_lead_closure_preserves_a_previous_optimizers_norm():
    model = nn.Linear(1, 1, bias=False)
    first = torch.optim.SGD(model.parameters(), lr=0.1)
    last = torch.optim.LBFGS(model.parameters(), lr=0.1, max_iter=2)
    sink = tq.MemorySink()
    calls = []

    def closure():
        last.zero_grad(set_to_none=True)
        calls.append(1)
        if len(calls) == 1:
            model.weight.grad = torch.full_like(model.weight, 7.0)
        return torch.tensor(1.0)

    with tq.init(model, sink=sink, grads=True, ends_step=last, layers=(), weights=False):
        model.weight.grad = torch.full_like(model.weight, 3.0)
        first.step()
        last.step(closure)
        ref = weakref.ref(first)
        del first
        gc.collect()
        assert ref() is None
    assert len(calls) == 2
    assert sink.records[0]["grad_norms"] == {"weight": 3.0}


def test_manual_overflow_is_recorded_before_close_even_without_scaler_update():
    model = nn.Linear(1, 1, bias=False)
    opt = torch.optim.AdamW(model.parameters())
    scaler = torch.amp.GradScaler("cpu")
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, auto_step=False, updates=True, scaler=scaler, layers=(), weights=False) as session:
        for n in range(2):
            opt.zero_grad()
            scaler.scale(model.weight.sum()).backward()
            if n:
                model.weight.grad.fill_(float("inf"))
            scaler.step(opt)
            session.record_updates(opt)
            session.step()
            if not n:
                scaler.update()
    scaler.update()
    assert [r.get("step_skipped") for r in sink.records] == [False, True]
    assert "update_rms" not in sink.records[-1]
    assert "update_rms" in sink.records[0]


def test_shared_row_stays_unavailable_on_a_third_write_then_resets():
    model = nn.Linear(1, 1, bias=False)
    adam = torch.optim.AdamW(model.parameters())
    other = Provider(model.parameters(), lr=0.1)
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, auto_step=False, updates=True, layers=(), weights=False) as session:
        model.weight.grad = torch.ones_like(model.weight)
        for optimizer in (adam, other, other):
            optimizer.step()
            session.record_updates(optimizer)
        session.step()
        other.step()
        session.record_updates(other)
        session.step()
    first, second = sink.records
    assert "update_rms" not in first
    assert "two optimizers" in str(first["update_not_read"])
    assert second["update_rms"] == pytest.approx({"weight": 0.1})


def test_unscale_alone_does_not_consume_a_skip():
    model = nn.Linear(1, 1, bias=False)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cpu")
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, auto_step=False, scaler=scaler, layers=(), weights=False) as session:
        scaler.scale(model.weight.sum()).backward()
        model.weight.grad.fill_(float("inf"))
        scaler.unscale_(opt)
        session.step()
        scaler.step(opt)
        session.step()
        scaler.update()
        session.step()
    assert [r.get("step_skipped") for r in sink.records] == [None, True, None]
