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


def test_a_manual_step_cut_and_called_again_keeps_the_scalers_skip():
    """A `session.step()` cut by Ctrl-C after it read the scaler's verdict is taken back; the call that ends the
    step next must read that verdict again (it was lost: the retried record held neither the skip nor the scale)."""
    model = nn.Linear(2, 1, bias=False)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cpu", init_scale=4.0)
    sink = tq.MemorySink()
    session = tq.init(model, sink=sink, auto_step=False, scaler=scaler, layers=(), weights=False)
    commit, calls = session._step_account.commit, []

    def cut_once(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return commit(*args, **kwargs)

    session._step_account.commit = cut_once
    for n in range(3):
        opt.zero_grad()
        scaler.scale(model(torch.ones(1, 2)).sum()).backward()
        if n == 1:
            model.weight.grad.fill_(float("inf"))
        scaler.step(opt)
        try:
            session.step()
        except KeyboardInterrupt:
            session.step()
        scaler.update()
    session.close()
    assert [r["step"] for r in sink.records] == [0, 1, 2]
    assert [r.get("step_skipped") for r in sink.records] == [False, True, False]
    assert [r.get("grad_scale") for r in sink.records] == [4.0, 4.0, 2.0]


@pytest.mark.parametrize("reader", ["provider", "adapter"])
def test_a_row_two_optimizers_wrote_stays_unread_on_every_step_when_the_second_ends_the_step(reader):
    """With `ends_step` the lead's step does not start a new record, so the claims on a record's rows must outlive
    it: cleared there, Adam's size for the shared weight was recorded from the second step on."""
    from tensorquill.capture_updates import SGDReader

    model = nn.Linear(2, 1, bias=False)
    adam = torch.optim.AdamW(model.parameters())
    if reader == "provider":
        other, extra = Provider(model.parameters(), lr=0.1), {}
    else:
        other, extra = torch.optim.SGD(model.parameters(), lr=0.1), {"update_adapters": {torch.optim.SGD: SGDReader()}}
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, updates=True, layers=(), weights=False, ends_step=other, **extra):
        for _ in range(3):
            model.weight.grad = torch.ones_like(model.weight)
            adam.step()
            other.step()
    assert len(sink.records) == 3
    assert all("update_rms" not in r for r in sink.records)
    assert "two optimizers" in str(sink.records[0]["update_not_read"])


def test_a_reading_made_before_a_step_that_raised_is_not_given_to_the_next_step():
    """A closure returned, the reader's `before()` ran, and the optimizer's step then raised: what was read is of an
    update never applied, and a next step whose closure is not called must not be given it."""
    from tensorquill import capture_updates as cu

    class Flaky(torch.optim.SGD):
        fail = True

        def step(self, closure=None):
            if self.fail:
                closure()
                raise RuntimeError("the step failed after its closure")
            return super().step()

    class Before(cu.UpdateReader):
        reads_before_step = True

        def before(self, optimizer):
            return {p: p.grad.detach().abs().mean() for g in optimizer.param_groups for p in g["params"]}

        def after(self, optimizer, before):
            return before

    model = nn.Linear(2, 1, bias=False)
    opt = Flaky(model.parameters(), lr=0.1)
    sink = tq.MemorySink()

    def closure():
        opt.zero_grad()
        loss = model(torch.ones(1, 2)).sum()
        loss.backward()
        return loss

    with tq.init(model, sink=sink, updates=True, layers=(), weights=False, update_adapters={opt: Before()}):
        with pytest.raises(RuntimeError, match="after its closure"):
            opt.step(closure)
        opt.fail = False
        opt.step(closure)
    assert len(sink.records) == 1
    assert "update_rms" not in sink.records[0]
    assert sink.records[0]["update_not_read"] == {"Flaky": cu.REASONS["closure"]}


def _scaled_run(cut, retry, direct_after):
    """Four iterations by hand with a GradScaler, the second skipped. `cut` is "before" (the commit raises) or
    "after" (the flush that follows the commit raises, so the record is kept); `retry` calls `session.step()` again;
    `direct_after` steps the optimizer without the scaler from the third iteration on."""
    model = nn.Linear(2, 1, bias=False)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cpu", init_scale=4.0)
    sink = tq.MemorySink()
    session = tq.init(model, sink=sink, auto_step=False, scaler=scaler, layers=(), weights=False, every=1)
    armed = [False]
    commit, flush = session._step_account.commit, session._flush

    def cut_commit(*args, **kwargs):
        if armed[0] and cut == "before":
            armed[0] = False
            raise KeyboardInterrupt
        return commit(*args, **kwargs)

    def cut_flush(*args, **kwargs):
        if armed[0] and cut == "after" and session._step_account.commit_cut is None:
            armed[0] = False
            raise KeyboardInterrupt
        return flush(*args, **kwargs)

    session._step_account.commit, session._flush = cut_commit, cut_flush
    for n in range(4):
        opt.zero_grad()
        scaled = n < 2 or not direct_after
        loss = model(torch.ones(1, 2)).sum()
        (scaler.scale(loss) if scaled else loss).backward()
        if n == 1:
            model.weight.grad.fill_(float("inf"))
        if scaled:
            scaler.step(opt)
        else:
            opt.step()
        armed[0] = n == 1
        try:
            session.step()
        except KeyboardInterrupt:
            if retry:
                session.step()
        if scaled:
            scaler.update()
    session.close()
    return [(r["step"], r.get("step_skipped"), r.get("grad_scale")) for r in sink.records]


def test_a_cut_after_the_commit_gives_no_verdict_back():
    """The record of the skipped step was kept, so its verdict must not be read a second time: not by a
    `session.step()` called again, and not at `scaler.update()` for the next record."""
    assert _scaled_run("after", retry=False, direct_after=True) == [
        (0, False, 4.0), (1, True, 4.0), (2, None, None), (3, None, None)]
    assert _scaled_run("after", retry=True, direct_after=False) == [
        (0, False, 4.0), (1, True, 4.0), (2, None, None), (3, False, 2.0), (4, False, 2.0)]


def test_a_verdict_given_back_and_not_read_again_is_let_go_at_the_scalers_update():
    """A step cut before its commit and not called again: its verdict must not land on the next record, which is
    of an update that did not go through the scaler."""
    assert _scaled_run("before", retry=False, direct_after=True) == [(0, False, 4.0), (1, None, None), (2, None, None)]
    assert _scaled_run("before", retry=True, direct_after=True) == [
        (0, False, 4.0), (1, True, 4.0), (2, None, None), (3, None, None)]
