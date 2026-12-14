"""What the capture says when an update reader leaves a parameter out (lane update-readers, Dec 14, 2026).

One reason per optimizer class, each new kind of reason said once: a later kind is written on the record of the step
it was found at, under the same key, joined to the earlier text with that step, at most
`capture_updates.REASONS_PER_OPTIMIZER` kinds a session. A buffer the optimizer left unwritten on a step the
GradScaler skipped for it is no fault and is not said; the same buffer on a step that was applied is. Also: a reader
whose output cannot be read is turned off and capture goes on, the session keeps no optimizer alive, and the reason
for an optimizer that keeps Adam's two moments in some of its groups says it keeps them.
"""

from __future__ import annotations

import gc
import math
import time
import weakref

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture_updates as cu
from tensorquill import evidence as ev
from tensorquill.divergence import first_divergence


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 3), nn.Tanh(), nn.Linear(3, 1))


NAMES = ["0.weight", "0.bias", "2.weight", "2.bias"]
FOREIGN = cu.REASONS["foreign"]


class Plain(torch.optim.Optimizer):
    def __init__(self, params, lr=0.1):
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.add_(p.grad, alpha=-group["lr"])


def grad_rms(optimizer):
    return {p: p.grad.norm() * (group["lr"] / math.sqrt(p.numel()))
            for group in optimizer.param_groups for p in group["params"] if p.grad is not None}


def _train(opt, model, steps, sink=None, every=1, **init):
    sink = sink or tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=every, updates=True, weights=False, layers=(), **init):
        for _ in range(steps):
            opt.zero_grad()
            model(torch.randn(8, 4)).pow(2).mean().backward()
            opt.step()
    return sink.records


def _changing_reader(plan):
    """A reader whose output on the n-th call is `plan(n, values)` applied to its measured values."""
    calls = []

    def reader(optimizer):
        calls.append(1)
        return plan(len(calls) - 1, grad_rms(optimizer))

    return reader


def _said_at(records):
    return {r["step"]: r["update_not_read"] for r in records if "update_not_read" in r}


def _first_param(values):
    return next(iter(values))


def _plan_two_kinds(n, values):
    if n <= 1:
        values[_first_param(values)] = "this reader reads no first matrix"
    if n == 4:
        values[torch.zeros(())] = torch.zeros(())
    return values


def test_a_later_reason_is_joined_to_the_first_on_the_record_of_its_step():
    """Said in the hook after step 4's update: the writer takes it when it builds step 4's record, and the text
    gives step 4."""
    model = _model()
    opt = Plain(model.parameters())
    records = _train(opt, model, 6, update_adapters={opt: _changing_reader(_plan_two_kinds)})
    assert _said_at(records) == {
        0: {"Plain": "this reader reads no first matrix"},
        4: {"Plain": f"this reader reads no first matrix; and from step 4: {FOREIGN}"},
    }


def test_not_checked_and_the_evidence_carry_the_later_reason_from_the_first_step():
    model = _model()
    opt = Plain(model.parameters())
    records = _train(opt, model, 6, update_adapters={opt: _changing_reader(_plan_two_kinds)})
    evidence = tensorquill.build_evidence(records)
    entry = next(n for n in evidence["not_checked"] if n["check"] == "update_size")
    joined = f"this reader reads no first matrix; and from step 4: {FOREIGN}"
    assert entry == {"check": "update_size", "kinds": ["update_spike"], "optimizers": ["Plain"],
                     "reason": f"Plain: {joined}", "step": 0}
    assert evidence["kind_checks"]["update_spike"]["reason"] == f"Plain: {joined}"


def test_the_joined_note_is_no_series_and_no_difference_to_compare():
    from test_divergence import make

    def notes(step):
        if step == 0:
            return {"update_not_read": {"Plain": "one"}}
        return {"update_not_read": {"Plain": f"one; and from step 4: {FOREIGN}"}} if step == 3 else {}

    result = first_divergence(make(extra=notes), make(run_id="b"))
    assert result["answer"] == "no_divergence"
    assert not any(name.startswith("update_not_read") for name in result["series"])
    assert "update_not_read" not in result["left_out"]["not_compared"]


def test_a_record_with_one_reason_reads_as_it_did():
    """A file written before this change has each optimizer's reason once: read as before."""
    records = [{"schema_version": 1, "run_id": "old", "step": step, "grad_norm": 1.0, "loss": 1.0} for step in range(4)]
    records[1]["update_not_read"] = {"SGD": "SGD is not Adam or AdamW: why"}
    entry = next(n for n in tensorquill.build_evidence(records)["not_checked"] if n["check"] == "update_size")
    assert entry == {"check": "update_size", "kinds": ["update_spike"], "optimizers": ["SGD"],
                     "reason": "SGD: SGD is not Adam or AdamW: why", "step": 1}


class SlowSink(tensorquill.MemorySink):
    """A sink whose every write takes 50 ms, so the writer lags the training thread by several steps."""

    def write(self, records):
        time.sleep(0.05)
        super().write(records)


@pytest.mark.parametrize("writer", ["prompt", "lagging"])
def test_at_most_three_kinds_of_reason_are_said_and_a_kind_is_said_once(writer):
    """The value refused on the device at step 3 is found by the writer, the reason "four" at step 5 by the training
    thread. Which of them takes the third place depended on whether the writer had built step 3's record before
    step 5's hooks ran (it failed once on a loaded machine, and always with the writer lagging); the writer now takes
    each reason at the record of its step, so the record is the same however far the writer lags."""

    def plan(n, values):
        first = _first_param(values)
        if n == 0:
            values[first] = "one"
        if n in (1, 2):
            values[first] = "two"
        if n == 3:
            values[first] = torch.tensor(float("nan"))
        if n == 5:
            values[first] = "four"
        return values

    model = _model()
    opt = Plain(model.parameters())
    sink = SlowSink() if writer == "lagging" else None
    records = _train(opt, model, 7, sink=sink, update_adapters={opt: _changing_reader(plan)})
    nan = cu.REASONS["refused_value"].format(name="0.weight")
    assert _said_at(records) == {
        0: {"Plain": "one"},
        1: {"Plain": "one; and from step 1: two"},
        3: {"Plain": f"one; and from step 1: two; and from step 3: {nan}"},
    }


def test_a_built_in_reason_is_kept_word_for_word():
    model = _model()
    records = _train(torch.optim.SGD(model.parameters(), lr=0.1), model, 3)
    assert _said_at(records) == {0: {"SGD": (
        "SGD is not Adam or AdamW: the update size is worked out from the two moments Adam keeps "
        "(exp_avg and exp_avg_sq), which this optimizer does not have")}}


class AmpBuffered(Plain):
    """Writes each parameter's update size into a 0-d buffer during its step, and takes the GradScaler's verdict
    itself (`_step_supports_amp_scaling`, as fused Adam does): on a step with an overflow it writes nothing, as a
    fused optimizer returns at once. On the steps in `unwritten` it leaves the buffers unwritten when it steps."""

    _step_supports_amp_scaling = True

    def __init__(self, params, lr=0.1, unwritten=()):
        super().__init__(params, lr)
        self.unwritten, self.count = set(unwritten), 0

    @torch.no_grad()
    def step(self, closure=None):
        found_inf, scale = getattr(self, "found_inf", None), getattr(self, "grad_scale", None)
        self.count += 1
        if found_inf is not None and float(found_inf) > 0:
            return
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad if scale is None else p.grad / scale
                buffer = self.state[p].setdefault("tq_rms", torch.zeros((), device=p.device))
                if self.count - 1 not in self.unwritten:
                    buffer.copy_(grad.float().norm() * (group["lr"] / math.sqrt(p.numel())))
                p.add_(grad, alpha=-group["lr"])

    def tensorquill_updates(self):
        return {p: self.state[p]["tq_rms"] for group in self.param_groups for p in group["params"]
                if "tq_rms" in self.state[p]}


def _amp_run(overflow_at=(), unwritten=(), steps=ev.UPDATE_WINDOW + 4):
    model = _model()
    opt = AmpBuffered(model.parameters(), lr=0.01, unwritten=unwritten)
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=4, updates=True, weights=False, layers=(), scaler=scaler):
        for i in range(steps):
            opt.zero_grad()
            scaler.scale(model(torch.randn(8, 4)).pow(2).mean()).backward()
            if i in overflow_at:
                model[0].weight.grad[0, 0] = float("inf")
            scaler.step(opt)
            scaler.update()
    return sink.records


def test_a_buffer_left_unwritten_on_a_step_the_scaler_skipped_is_not_said():
    at = ev.UPDATE_WINDOW + 1
    records = _amp_run(overflow_at={at})
    skipped = [r for r in records if r.get("step_skipped")]
    assert [r["step"] for r in skipped] == [at]
    assert "update_rms" not in skipped[0]
    assert all(list(r["update_rms"]) == NAMES for r in records if not r.get("step_skipped"))
    assert not any("update_not_read" in r for r in records)
    evidence = tensorquill.build_evidence(records)
    assert evidence["kind_checks"]["update_spike"]["value"] == "checked"
    assert not any(n["check"] == "update_size" for n in evidence.get("not_checked", []))


def test_the_same_unwritten_buffer_on_a_step_that_was_applied_is_said():
    at = ev.UPDATE_WINDOW + 1
    records = _amp_run(unwritten={at})
    assert not any(r.get("step_skipped") for r in records)
    assert "update_rms" not in records[at]
    assert _said_at(records) == {at: {"AmpBuffered": cu.REASONS["stale"].format(name="0.weight")}}


def test_a_reader_whose_output_cannot_be_read_is_turned_off_and_capture_goes_on():
    calls = []

    def reader(optimizer):
        calls.append(1)
        return [(p, value, "extra") for p, value in grad_rms(optimizer).items()]

    model = _model()
    opt = Plain(model.parameters())
    records = _train(opt, model, 3, update_adapters={opt: reader})
    assert len(calls) == 1 and [r["step"] for r in records] == [0, 1, 2]
    assert all("grad_norm" in r and "update_rms" not in r for r in records)
    assert _said_at(records)[0]["Plain"].startswith("what its update reader gave could not be read (ValueError")


def test_a_parameter_given_twice_keeps_its_first_value():
    def reader(optimizer):
        values = grad_rms(optimizer)
        first = _first_param(values)
        return [*values.items(), (first, torch.full((), 123.0))]

    model = _model()
    opt = Plain(model.parameters())
    records = _train(opt, model, 2, update_adapters={opt: reader})
    assert all(list(r["update_rms"]) == NAMES and r["update_rms"]["0.weight"] < 1 for r in records)


@pytest.mark.parametrize("how", ["method", "instance reader"])
def test_the_session_keeps_no_optimizer_alive(how):
    class Provides(Plain):
        def tensorquill_updates(self):
            return grad_rms(self)

    model = _model()
    opt = (Provides if how == "method" else Plain)(model.parameters())
    adapters = {} if how == "method" else {"update_adapters": {opt: grad_rms}}
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(), **adapters)
    for _ in range(2):
        opt.zero_grad()
        model(torch.randn(8, 4)).sum().backward()
        opt.step()
    gone = weakref.ref(opt)
    del opt, adapters
    gc.collect()
    try:
        assert gone() is None
    finally:
        session.close()
    assert all(list(r["update_rms"]) == NAMES for r in sink.records)


class HalfAdam(torch.optim.Optimizer):
    """AdamW on its first group and momentum on its second, as nanochat's MuonAdamW runs AdamW beside Muon."""

    def __init__(self, first, second):
        super().__init__([{"params": first, "adam": True}, {"params": second, "adam": False}], {"lr": 0.01})

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if group["adam"]:
                    state.setdefault("exp_avg", torch.zeros_like(p)).lerp_(p.grad, 0.1)
                    state.setdefault("exp_avg_sq", torch.zeros_like(p)).lerp_(p.grad.square(), 0.001)
                    p.sub_(state["exp_avg"] / (state["exp_avg_sq"].sqrt() + 1e-8), alpha=group["lr"])
                else:
                    state.setdefault("momentum_buffer", torch.zeros_like(p)).mul_(0.9).add_(p.grad)
                    p.sub_(state["momentum_buffer"], alpha=group["lr"])


def test_an_optimizer_that_keeps_the_two_moments_in_some_groups_is_not_told_it_lacks_them():
    model = _model()
    opt = HalfAdam([model[0].weight, model[0].bias], [model[2].weight, model[2].bias])
    records = _train(opt, model, 2)
    assert _said_at(records) == {0: {"HalfAdam": (
        "HalfAdam is not Adam or AdamW: it keeps exp_avg and exp_avg_sq, but its update is not known to be worked out "
        "from them by Adam's formula")}}


def test_a_reader_that_reads_before_the_step_does_not_fix_another_optimizers_reason_before_its_first_step():
    from tensorquill.capture_updates import SGDReader

    model = _model()
    opt = HalfAdam([model[0].weight, model[0].bias], [model[2].weight, model[2].bias])
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(),
                          update_adapters={torch.optim.SGD: SGDReader()}):
        for _ in range(2):
            opt.zero_grad()
            model(torch.randn(8, 4)).sum().backward()
            opt.step()
    assert _said_at(sink.records) == {0: {"HalfAdam": (
        "HalfAdam is not Adam or AdamW: it keeps exp_avg and exp_avg_sq, but its update is not known to be worked out "
        "from them by Adam's formula")}}


def test_torchs_adam_variants_get_one_sentence_before_and_after_their_first_step():
    from tensorquill.capture import _not_adam

    for make in (torch.optim.NAdam, torch.optim.RAdam):
        model = _model()
        opt = make(model.parameters())
        before = _not_adam(opt)
        model(torch.randn(8, 4)).sum().backward()
        opt.step()
        assert _not_adam(opt) == before and "it keeps exp_avg and exp_avg_sq" in before
