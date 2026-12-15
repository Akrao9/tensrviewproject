"""Faults found in a review of the update readers (Dec 14, 2026), each held by a test that fails without its fix.

- The reasons said for an optimizer class are joined with no lock, so a `close()` made inside the join (as a signal
  handler's, on the thread that is joining) returns, where a lock held there was taken again and never given back.
- On the pinned flush, a reason said while the writer is placing a class's reasons on an earlier record reaches
  the record of its step; it was lost.
- Each reason is written on the record of the step it was found at, so what a record says no longer depends on how
  far the writer lags the training thread (with a lagging writer a reason the writer found could lose its place to
  one found later); a reason found at a step that gets no record is written on the last record at close.
- Which optimizer wrote a row is claimed for one record only, so hand-driven steps (`auto_step=False`, no pre-step
  hook) no longer carry one step's claims into the next, where a parameter stepped by one optimizer and then by
  another was told shared and left out of `update_rms`.
- What a reader's `before()` gives is refused unless each value is a detached 0-d tensor, None or a reason; a
  reader whose `after()` gives None is said to have given None; an unread optimizer is named also when a reader of
  its class spoke first; an Adam-only session does no per-parameter claim work; and SGDReader's path through a
  compiled model reads the change the step applied.
"""

from __future__ import annotations

import linecache
import math
import sys
import threading
import time

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture
from tensorquill import capture_updates as cu

NAMES = ["0.weight", "0.bias", "2.weight", "2.bias"]


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 3), nn.Tanh(), nn.Linear(3, 1))


class Plain(torch.optim.Optimizer):
    def __init__(self, params, lr=0.1):
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.add_(p.grad, alpha=-group["lr"])


class Lion(torch.optim.Optimizer):
    """Sign descent that writes each parameter's update size into a buffer of its own during the step."""

    def __init__(self, params, lr=0.01):
        super().__init__(params, {"lr": lr})
        self._sizes: dict[torch.Tensor, torch.Tensor] = {}

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    direction = p.grad.sign()
                    size = (direction * group["lr"]).norm() / math.sqrt(p.numel())
                    self._sizes.setdefault(p, torch.zeros(())).copy_(size)
                    p.add_(direction, alpha=-group["lr"])

    def tensorquill_updates(self):
        return dict(self._sizes)


def grad_rms(optimizer):
    return {p: p.grad.norm() * (group["lr"] / math.sqrt(p.numel()))
            for group in optimizer.param_groups for p in group["params"] if p.grad is not None}


def _loss(model):
    return model(torch.randn(8, 4)).pow(2).mean()


def _said(records):
    out = {}
    for record in records:
        out.update(record.get("update_not_read", {}))
    return out


def test_a_close_made_while_a_reason_is_joined_returns():
    """`close()` called inside `_join_update_reason` on the thread that is joining, as a signal handler's would
    be, with two reasons already said on the step: it hung on the lock the interrupted join held. The loop runs on a
    thread of its own so that a hang fails the test after 60 s instead of holding the suite."""
    done, errors, held = threading.Event(), [], {}
    code = cu.UpdateTracker._join_update_reason.__code__

    def train():
        try:
            model = _model()
            opt = Plain(model.parameters())
            calls = []

            def reader(optimizer):
                calls.append(1)
                values = grad_rms(optimizer)
                if len(calls) == 3:
                    first, second = list(values)[:2]
                    values[first] = "this reader reads no first matrix"
                    values[torch.zeros(())] = torch.zeros(())
                    del values[second]
                return values

            sink = tensorquill.MemorySink()
            session = held["session"] = tensorquill.init(model, sink=sink, every=1, updates=True, weights=False,
                                                         layers=(), update_adapters={opt: reader})
            joins = [0]

            def tracer(frame, event, arg):
                if frame.f_code is not code:
                    return None
                joins[0] += 1
                if joins[0] != 3:
                    return None
                lines = [0]

                def local(frame, event, arg):
                    if event == "line":
                        lines[0] += 1
                        if lines[0] == 2 and "closed" not in held:
                            held["closed"] = True
                            session.close()
                    return local

                return local

            sys.settrace(tracer)
            try:
                for _ in range(5):
                    opt.zero_grad()
                    _loss(model).backward()
                    opt.step()
            finally:
                sys.settrace(None)
            held["records"] = sink.records
        except BaseException as error:
            errors.append(error)
        finally:
            done.set()

    threading.Thread(target=train, daemon=True).start()
    assert done.wait(60), "close() made inside the join of a reason did not return"
    assert errors == []
    assert held["closed"] and held["session"]._closed
    records = held["records"]
    assert [r["step"] for r in records][:2] == [0, 1]
    assert all(sorted(r["update_rms"]) == sorted(NAMES) for r in records[:2])


def test_a_reason_said_while_the_writer_places_the_reasons_reaches_its_record(monkeypatch):
    """On the pinned flush the writer decides what each record says. It is held (a trace on the writer thread) just
    after it has copied a class's reasons for a record after step 0, until the training thread has said a second
    reason of that class at a later step and taken one more step (training goes on until the writer is held, at
    most 400 steps): the joined text must reach that step's record. At
    874e9c06 the same window lay between the writer reading a class's text and marking it written, and the second
    reason was lost."""
    from test_pinned_flush import FakeCopies

    copies = FakeCopies("eager")
    monkeypatch.setattr(capture, "_pinned_backend", lambda device: copies)
    writer_in, second_said, held, said_at = threading.Event(), threading.Event(), [], []

    def tracer(frame, event, arg):
        if frame.f_code.co_name != "_place_reasons":
            return None

        def local(frame, event, arg):
            if (event == "line" and not held and frame.f_locals.get("name") == "Plain"
                    and frame.f_locals.get("step", 0) >= 1
                    and "taken, kept = placed.get" in linecache.getline(frame.f_code.co_filename, frame.f_lineno)):
                held.append(frame.f_locals["step"])
                writer_in.set()
                second_said.wait(20)
            return local

        return local

    model = _model()
    opt = Plain(model.parameters())
    calls = []

    def reader(optimizer):
        calls.append(1)
        values = grad_rms(optimizer)
        if len(calls) == 1:
            values[next(iter(values))] = "this reader reads no first matrix"
        elif said_at and len(calls) == said_at[0] + 2:
            second_said.set()
        elif not said_at and writer_in.is_set():
            said_at.append(len(calls) - 1)
            values[torch.zeros(())] = torch.zeros(())
        return values

    sink = tensorquill.MemorySink()
    threading.settrace(tracer)
    try:
        session = tensorquill.init(model, sink=sink, every=2, updates=True, weights=False, layers=(),
                                   pinned_flush=True, update_adapters={opt: reader})
    finally:
        threading.settrace(None)
    try:
        assert session.pinned_flush
        for _ in range(400):
            opt.zero_grad()
            _loss(model).backward()
            opt.step()
            if second_said.is_set() and len(calls) >= said_at[0] + 3:
                break
    finally:
        second_said.set()
        session.close()
    assert len(held) == 1 and len(said_at) == 1 and held[0] < said_at[0]
    said = {r["step"]: r["update_not_read"]["Plain"] for r in sink.records if "Plain" in r.get("update_not_read", {})}
    step = said_at[0]
    assert said == {0: "this reader reads no first matrix",
                    step: f"this reader reads no first matrix; and from step {step}: {cu.REASONS['foreign']}"}

def _switch(model):
    first, second = Lion(model.parameters()), torch.optim.Adam(model.parameters(), lr=1e-3)
    return lambda i: first if i < 3 else second


def _recreated(model):
    made = {}

    def pick(i):
        if i in (0, 3):
            made["optimizer"] = Lion(model.parameters())
        return made["optimizer"]

    return pick


def _alternate(model):
    first, second = Lion(model.parameters()), torch.optim.Adam(model.parameters(), lr=1e-3)
    return lambda i: first if i % 2 == 0 else second


PLANS = {"switch": _switch, "recreated": _recreated, "alternate": _alternate}


@pytest.mark.parametrize("plan", PLANS)
def test_hand_driven_steps_carry_no_claim_into_the_next_step(plan):
    """With `auto_step=False` no pre-step hook runs, and one step's claims were kept into the next: the step after
    a reader-read optimizer was replaced or alternated with another had every parameter told shared and no
    `update_rms`."""
    model = _model()
    pick = PLANS[plan](model)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1, updates=True, weights=False, layers=(), auto_step=False)
    for i in range(6):
        opt = pick(i)
        opt.zero_grad()
        _loss(model).backward()
        opt.step()
        session.record_updates(opt)
        session.step()
    session.close()
    assert [sorted(r.get("update_rms", {})) for r in sink.records] == [sorted(NAMES)] * 6
    assert _said(sink.records) == {}


@pytest.mark.parametrize("plan", PLANS)
def test_automatic_steps_carry_no_claim_into_the_next_step(plan):
    """The same optimizers under automatic steps: each record is read whole and nothing is told shared."""
    model = _model()
    pick = PLANS[plan](model)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=1, updates=True, weights=False, layers=()):
        for i in range(6):
            opt = pick(i)
            opt.zero_grad()
            _loss(model).backward()
            opt.step()
    assert [sorted(r.get("update_rms", {})) for r in sink.records] == [sorted(NAMES)] * 6
    assert _said(sink.records) == {}


class Hoarder(cu.UpdateReader):
    """Keeps each gradient whole from before the step to after it, which a reader may not do."""

    reads_before_step = True

    def before(self, optimizer):
        return {p: p.grad.clone() for group in optimizer.param_groups for p in group["params"] if p.grad is not None}

    def after(self, optimizer, before):
        lr = optimizer.param_groups[0]["lr"]
        return {p: grad.norm() * (lr / math.sqrt(p.numel())) for p, grad in (before or {}).items()}


def test_a_before_that_gives_a_full_size_tensor_is_refused_as_pending():
    model = _model()
    opt = Plain(model.parameters())
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=1, updates=True, weights=False, layers=(),
                          update_adapters={opt: Hoarder()}) as session:
        for _ in range(3):
            opt.zero_grad()
            _loss(model).backward()
            opt.step()
            assert session._updates_tracker._pending == {}
    assert not any("update_rms" in r for r in sink.records)
    assert _said(sink.records) == {"Plain": cu.REASONS["pending"]}


def test_an_unread_instance_is_named_after_a_reader_of_its_class_spoke():
    """Two SGD optimizers, one read by a reader that says a reason at the first step: the other, read by nothing, is
    named too (its sentence joined to the reader's), where the reader's reason stood alone for the class."""
    model = _model()
    read = torch.optim.SGD([model[0].weight, model[0].bias], lr=0.1)
    unread = torch.optim.SGD([model[2].weight, model[2].bias], lr=0.1)

    def reader(optimizer):
        values = grad_rms(optimizer)
        values[next(iter(values))] = "this reader reads no first matrix"
        return values

    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=1, updates=True, weights=False, layers=(),
                          update_adapters={read: reader}):
        for _ in range(3):
            read.zero_grad()
            unread.zero_grad()
            _loss(model).backward()
            read.step()
            unread.step()
    said = _said(sink.records)["SGD"]
    assert said.startswith("this reader reads no first matrix; and from step 0: SGD is not Adam or AdamW: ")
    assert all(sorted(r["update_rms"]) == ["0.bias"] for r in sink.records)


def test_an_after_that_gives_none_is_said_to_have_given_none():
    model = _model()
    opt = Plain(model.parameters())
    calls = []
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=1, updates=True, weights=False, layers=(),
                          update_adapters={opt: lambda optimizer: calls.append(1)}):
        for _ in range(3):
            opt.zero_grad()
            _loss(model).backward()
            opt.step()
    assert _said(sink.records) == {"Plain": cu.REASONS["not_mapping"].format(kind="None")}
    assert calls == [1]


def test_an_adam_only_session_makes_no_claim(monkeypatch):
    """Claims exist to tell a parameter two optimizers wrote when one is read by a reader: an Adam-only session with
    updates=True makes none (no per-parameter host work per step), and one with a reader does."""
    made = []
    original = cu.UpdateTracker._claim_rows

    def counting(self, optimizer, indices, by_reader, buf):
        made.append(by_reader)
        return original(self, optimizer, indices, by_reader, buf)

    monkeypatch.setattr(cu.UpdateTracker, "_claim_rows", counting)
    for make in (lambda m: torch.optim.Adam(m.parameters(), lr=1e-3),
                 lambda m: torch.optim.AdamW(m.parameters(), lr=1e-3, foreach=True)):
        model = _model()
        opt = make(model)
        sink = tensorquill.MemorySink()
        with tensorquill.init(model, sink=sink, every=1, updates=True, weights=False, layers=()):
            for _ in range(4):
                opt.zero_grad()
                _loss(model).backward()
                opt.step()
        assert all(sorted(r["update_rms"]) == sorted(NAMES) for r in sink.records)
    assert made == []
    model = _model()
    opt = Lion(model.parameters())
    with tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, updates=True, weights=False, layers=()):
        opt.zero_grad()
        _loss(model).backward()
        opt.step()
    assert made == [True]


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_sgd_reader_under_a_compiled_model_reads_the_change_with_no_graph_break(backend):
    """SGDReader's before-the-step path (Nesterov with coupled decay) beside a compiled model: no graph break, no
    recompile, and each recorded size equals the parameter's actual change (float32, 2e-4)."""
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=0.01, foreach=True)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=3, updates=True, weights=False,
                               update_adapters={torch.optim.SGD: cu.SGDReader()})
    compiled = torch.compile(model, backend=backend)
    torch._dynamo.utils.counters.clear()
    changes = []
    with torch._dynamo.config.patch(error_on_recompile=True):
        for _ in range(6):
            opt.zero_grad()
            compiled(torch.randn(8, 4)).pow(2).mean().backward()
            before = {name: p.detach().clone() for name, p in model.named_parameters()}
            opt.step()
            changes.append({name: ((p.detach() - before[name]).norm() / math.sqrt(p.numel())).item()
                            for name, p in model.named_parameters()})
    session.close()
    assert dict(torch._dynamo.utils.counters["graph_break"]) == {}
    assert torch._dynamo.utils.counters["frames"]["ok"] >= 1
    assert [r["step"] for r in sink.records] == list(range(6))
    for record, change in zip(sink.records, changes):
        assert sorted(record["update_rms"]) == sorted(NAMES)
        for name in NAMES:
            assert record["update_rms"][name] == pytest.approx(change[name], rel=2e-4)


class SlowSink(tensorquill.MemorySink):
    """A sink whose every write takes 50 ms, so the writer lags the training thread by several steps."""

    def write(self, records):
        time.sleep(0.05)
        super().write(records)


class Failing(Plain):
    """Plain, whose step raises on its call `fail_at` (from 0)."""

    def __init__(self, params, fail_at):
        super().__init__(params)
        self.calls, self.fail_at = 0, fail_at

    def step(self, closure=None):
        self.calls += 1
        if self.calls - 1 == self.fail_at:
            raise RuntimeError("the step broke")
        return super().step(closure)


def _planned(optimizer_calls):
    calls = []

    def reader(optimizer):
        n = len(calls)
        calls.append(1)
        values = grad_rms(optimizer)
        first = next(iter(values))
        if n == optimizer_calls * 0:
            values[first] = "one"
        if n == optimizer_calls * 2:
            values[torch.zeros(())] = torch.zeros(())
        if n == optimizer_calls * 5:
            values[first] = torch.tensor(float("nan"))
        if n == optimizer_calls * 6:
            values[first] = "last"
        return values

    return reader


class BeforeReader:
    """Reads before the step; its `before()` raises on call `raise_at`, its `after()` says "early" on call 1."""

    reads_before_step = True

    def __init__(self, raise_at):
        self.calls, self.raise_at = 0, raise_at

    def before(self, optimizer):
        self.calls += 1
        if self.calls - 1 == self.raise_at:
            raise ValueError("before broke")
        return None

    def after(self, optimizer, pending):
        values = grad_rms(optimizer)
        if self.calls - 1 == 1:
            values[next(iter(values))] = "early"
        return values


FOREIGN = cu.REASONS["foreign"]
NAN_REFUSED = cu.REASONS["refused_value"].format(name="0.weight")
RAISED = "its update reader raised ValueError: before broke"
SGD_UNREAD = ("SGD is not Adam or AdamW: the update size is worked out from the two moments Adam keeps "
              "(exp_avg and exp_avg_sq), which this optimizer does not have")
PLANNED = {0: "one", 2: f"one; and from step 2: {FOREIGN}",
           5: f"one; and from step 2: {FOREIGN}; and from step 5: {NAN_REFUSED}"}
WHERE = {
    "automatic": PLANNED,
    "hand_driven": PLANNED,
    "flush_between_two_optimizers": PLANNED,
    "before_raises": {1: "early", 3: f"early; and from step 3: {RAISED}"},
    "step_raises_then_close": {1: "early", 2: f"early; and from step 3: {RAISED}"},
    "an_unread_optimizer_then_a_reader_of_its_class": {0: SGD_UNREAD, 5: f"{SGD_UNREAD}; and from step 5: late"},
}


def _scenario(name, sink, pinned):
    model = _model()
    options = dict(sink=sink, every=1, updates=True, weights=False, layers=(), pinned_flush=pinned)
    if name in ("automatic", "hand_driven"):
        opt = Plain(model.parameters())
        session = tensorquill.init(model, update_adapters={opt: _planned(1)}, auto_step=name == "automatic",
                                   **options)
        for _ in range(7):
            opt.zero_grad()
            _loss(model).backward()
            opt.step()
            if name == "hand_driven":
                session.record_updates(opt)
                session.step()
        session.close()
    elif name == "an_unread_optimizer_then_a_reader_of_its_class":
        params = list(model.parameters())
        unread, opt = torch.optim.SGD(params[:2], lr=0.1), torch.optim.SGD(params[2:], lr=0.1)
        calls = []

        def late(optimizer):
            calls.append(1)
            values = grad_rms(optimizer)
            if len(calls) == 6:
                values[next(iter(values))] = "late"
            return values

        session = tensorquill.init(model, update_adapters={opt: late}, **options)
        for _ in range(9):
            unread.zero_grad()
            opt.zero_grad()
            _loss(model).backward()
            unread.step()
            opt.step()
        session.close()
    elif name == "flush_between_two_optimizers":
        params = list(model.parameters())
        opt, second = Plain(params[:2]), Plain(params[2:])
        first, reader = opt, _planned(2)
        session = tensorquill.init(model, update_adapters={first: reader, second: reader}, **options)
        for _ in range(7):
            first.zero_grad()
            second.zero_grad()
            _loss(model).backward()
            first.step()
            session.flush()
            second.step()
        session.close()
    else:
        raising = name == "before_raises"
        opt = Plain(model.parameters()) if raising else Failing(model.parameters(), fail_at=3)
        session = tensorquill.init(model, update_adapters={opt: BeforeReader(3)}, **options)
        try:
            for _ in range(6):
                opt.zero_grad()
                _loss(model).backward()
                opt.step()
        except RuntimeError:
            assert not raising
        session.close()
    said = {r["step"]: r["update_not_read"] for r in sink.records if "update_not_read" in r}
    assert all(list(notes) == [type(opt).__name__] for notes in said.values()), said
    return {step: notes[type(opt).__name__] for step, notes in said.items()}


@pytest.mark.parametrize("pinned", [False, True], ids=["flush", "pinned"])
@pytest.mark.parametrize("writer", ["prompt", "lagging"])
@pytest.mark.parametrize("name", list(WHERE))
def test_each_reason_is_written_on_the_record_of_its_step_however_far_the_writer_lags(name, writer, pinned,
                                                                                      monkeypatch):
    """The same reasons on the same records with a writer that keeps up and one that lags by several steps, on the
    flush and the pinned flush: on automatic and hand-driven steps, with a `flush()` between two optimizers of one
    class, with a `before()` that raises, with a step that raises before `close()`, whose reason has no record
    of its own and is written on the last one, and with an optimizer no reader reads whose built-in reason was
    written at step 0 before a reader of its class gives one at step 5 (with a lagging writer the built-in reason
    was written a second time, on a record that moved with the lag). Two kinds the training thread finds and one the writer finds (the
    refused NaN at step 5) fill the three places, so the fourth ("last", step 6) is never said. At 874e9c06 the
    records said each reason on the first record written after it was known, which moved with the writer's lag."""
    if pinned:
        from test_pinned_flush import FakeCopies

        copies = FakeCopies("eager")
        monkeypatch.setattr(capture, "_pinned_backend", lambda device: copies)
    sink = SlowSink() if writer == "lagging" else tensorquill.MemorySink()
    assert _scenario(name, sink, pinned) == WHERE[name]
