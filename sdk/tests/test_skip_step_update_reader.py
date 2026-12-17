"""The update size of an AdamW that skips by a factor (OLMo-core's SkipStepAdamW), read by `SkipStepAdamWReader`
registered through `init(update_adapters=...)`. These run in the plain CI jobs on `FactorAdamW`, written here to step
as SkipStepAdamW 2.6.0's for-loop step does, so no OLMo-core is needed; the OLMo-core job runs the reader on
SkipStepAdamW itself (`test_olmo_core_callback.py`).

Each applied update's size is compared with the weights' own change (float64, weight decay 0), never with the
reader's formula."""

from __future__ import annotations

import math
import warnings

import pytest
import torch

import tensorquill
from tensorquill.capture_updates import SkipStepAdamWReader


class FactorSkipBase(torch.optim.Optimizer):
    """A base for optimizers that decide on the device whether to apply their update, as OLMo-core's skip-step base:
    `step_skipped` is `1 - factor` of the last step, a CPU 0 before the first. The factor of the i-th step is
    planted: `factors[i]`, 1 past the list."""

    def __init__(self, params, defaults, factors=()):
        super().__init__(params, defaults)
        self.factors, self.calls, self._step_skipped = list(factors), 0, None

    @property
    def step_skipped(self) -> torch.Tensor:
        return self._step_skipped if self._step_skipped is not None else torch.tensor(0.0)

    def _factor(self) -> torch.Tensor:
        if self.calls == 0:
            device = self.param_groups[0]["params"][0].device
            self.planned = torch.tensor([*self.factors, 1.0], device=device)
        factor = self.planned[min(self.calls, len(self.factors))]
        self.calls += 1
        self._step_skipped = 1 - factor
        return factor


class FactorAdamW(FactorSkipBase):
    """SkipStepAdamW's step (OLMo-core 2.6.0, `adamw_step`), written out: the decay, both moments, the update and,
    with `stepfix`, the step count multiplied by the factor; the bias corrections from the step count before it
    moves (`step + 1`)."""

    def __init__(self, params, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, factors=(), stepfix=True):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay), factors)
        self.stepfix = stepfix

    @torch.no_grad()
    def step(self, closure=None):
        factor = self._factor()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                m, v, step, grad = state["exp_avg"], state["exp_avg_sq"], state["step"], p.grad
                p.mul_(1 - factor * (group["lr"] * group["weight_decay"]))
                m.lerp_(grad.type_as(m), (factor * (1 - beta1)).type_as(m))
                v.mul_(1 - factor * (1 - beta2))
                v.add_(factor * grad * grad, alpha=1 - beta2)
                bias1, bias2 = 1 - beta1 ** (step + 1), 1 - beta2 ** (step + 1)
                denom = (v.sqrt() / bias2.sqrt()).add_(group["eps"])
                update = -(group["lr"] / bias1) * torch.div(m, denom)
                update.mul_(factor)
                p.add_(update)
                if self.stepfix:
                    step.add_(factor)


class FactorSign(FactorSkipBase):
    """Another optimizer on the same base (a sign step, as Lion's), with no reader of its own."""

    def __init__(self, params, lr=1e-2, factors=()):
        super().__init__(params, dict(lr=lr), factors)

    @torch.no_grad()
    def step(self, closure=None):
        factor = self._factor()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.add_(p.grad.sign() * factor, alpha=-group["lr"])


class OwnStepAdamW(FactorAdamW):
    @torch.no_grad()
    def step(self, closure=None):
        return super().step(closure)


SKIPS = [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0]


def _model() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3)).double()


def _train(factors=SKIPS, *, flag=True, auto=False, optimizer=FactorAdamW, adapters=None, between=None, **opt):
    """Train `len(factors)` updates; returns the records and, for each update, each parameter's true update size
    (`||after - before|| / sqrt(n)`). With `auto` the optimizer hooks read the updates and end the steps, so no
    skip flag reaches the record; else the loop calls `record_updates` after the step and gives the flag when `flag`.
    `between(optimizer)` runs between the step and `record_updates`."""
    model = _model()
    optim = optimizer(model.parameters(), factors=factors, **opt)
    sink = tensorquill.MemorySink()
    adapters = {FactorAdamW: SkipStepAdamWReader()} if adapters is None else adapters
    session = tensorquill.init(model, sink=sink, capture="full", every=4, auto_step=auto, updates=True,
                               update_adapters=adapters, run_id="factor")
    truths = []
    for i in range(len(factors)):
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        model(torch.randn(5, 4, dtype=torch.float64)).square().mean().backward()
        optim.step()
        if not auto:
            if between is not None:
                between(optim)
            session.record_updates(optim)
        optim.zero_grad()
        if not auto:
            session.step(skipped=optim.step_skipped if flag else None)
        truths.append({name: ((p.detach() - before[name]).norm() / math.sqrt(p.numel())).item()
                       for name, p in model.named_parameters()})
    session.close()
    return sink.records, truths


@pytest.mark.parametrize("stepfix", [True, False], ids=["stepfix", "no-stepfix"])
@pytest.mark.parametrize("auto", [False, True], ids=["manual", "auto"])
def test_each_applied_update_is_the_weights_change_also_after_skips(stepfix, auto):
    """Applied updates before and after the skips equal the weights' change. With `stepfix` the optimizer's step
    count stops at a skip, so after one it is behind the session's numbering; without it the count never moves and
    the bias corrections stay those of the first step."""
    records, truths = _train(stepfix=stepfix, auto=auto)
    applied = [i for i, f in enumerate(SKIPS) if f == 1.0]
    assert [r["step"] for r in records if "update_rms" in r] == [records[i]["step"] for i in applied]
    for i in applied:
        sizes = records[i]["update_rms"]
        assert sizes.keys() == truths[i].keys()
        for name, size in sizes.items():
            assert size == pytest.approx(truths[i][name], rel=1e-6), (i, name)
    assert [r["update_not_read"] for r in records if "update_not_read" in r] == []


def test_with_the_flag_given_a_skipped_update_has_no_size_and_nothing_is_said():
    records, _ = _train()
    skipped = [r for r, f in zip(records, SKIPS) if f == 0.0]
    assert [r["step_skipped_by"] for r in skipped] == ["optimizer"] * 3
    assert all("update_rms" not in r for r in skipped)
    assert all("update_not_read" not in r for r in records)


@pytest.mark.parametrize("auto", [True, False], ids=["auto", "manual-no-flag"])
def test_with_no_flag_given_the_readers_flag_reports_a_skipped_update_as_the_optimizers(auto):
    """The optimizer hooks end the steps (`auto_step`), or the loop reads the updates and gives `step()` no
    `skipped=`: the reader hands the optimizer's own flag to the step, so each skipped update reads skipped by the
    optimizer, with no size, and nothing is said; the applied ones read applied, from the optimizer alone, and no
    check is claimed of a loss scaler."""
    records, truths = _train(auto=auto, flag=False)
    skipped = [i for i, f in enumerate(SKIPS) if f == 0.0]
    assert [i for i, r in enumerate(records) if r["step_skipped"]] == skipped
    assert all(records[i]["step_skipped_by"] == "optimizer" and "update_rms" not in records[i] for i in skipped)
    assert all(truths[i][name] == 0.0 for i in skipped for name in truths[i])
    assert all(r["step_skipped_from"] == "optimizer" for r in records)
    assert [r["update_not_read"] for r in records if "update_not_read" in r] == []
    evidence = tensorquill.build_evidence(records)
    assert evidence["skipped_updates"]["optimizer"] == 3 and "not_checked" not in evidence
    assert evidence["kind_checks"]["update_spike"]["value"] != "unavailable"


def test_a_flag_handed_over_inside_not_a_step_is_not_on_the_next_steps_record():
    """A warm-up update inside `not_a_step()` that the optimizer skipped, read with `record_updates`: the flag the reader
    handed over is the marker's, gone at its end: the update after it, read without `record_updates` (which would hand
    over a flag of its own), has no verdict, and the next reads applied."""
    model = _model()
    optim = FactorAdamW(model.parameters(), factors=[0.0, 1.0, 1.0])
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, auto_step=False, updates=True,
                               update_adapters={FactorAdamW: SkipStepAdamWReader()}, run_id="factor")
    with session.not_a_step():
        model(torch.randn(5, 4, dtype=torch.float64)).square().mean().backward()
        optim.step()
        session.record_updates(optim)
        optim.zero_grad()
    for update in range(2):
        model(torch.randn(5, 4, dtype=torch.float64)).square().mean().backward()
        optim.step()
        if update:
            session.record_updates(optim)
        optim.zero_grad()
        session.step()
    session.close()
    assert [r.get("step_skipped") for r in sink.records] == [None, False]


def test_a_skipped_given_at_the_step_call_is_the_verdict_and_the_readers_flag_is_not_added():
    """The loop says `skipped=False` at every step call, the caller's word: the record says so even where the optimizer
    skipped, as the caller's verdict, and the reader's flag adds nothing to it."""
    model = _model()
    optim = FactorAdamW(model.parameters(), factors=SKIPS)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, auto_step=False, updates=True,
                               update_adapters={FactorAdamW: SkipStepAdamWReader()}, run_id="factor")
    for _ in SKIPS:
        model(torch.randn(5, 4, dtype=torch.float64)).square().mean().backward()
        optim.step()
        session.record_updates(optim)
        optim.zero_grad()
        session.step(skipped=False)
    session.close()
    assert all(r["step_skipped"] is False and "step_skipped_by" not in r and "step_skipped_from" not in r
               for r in sink.records)


def _beside_adamw(order, *, auto, every, given_flag=False):
    """A plain AdamW on the first layer and a `FactorAdamW` that skips at SKIPS on the last, stepped in `order` ("af":
    the AdamW first), for `len(SKIPS)` updates; with `auto` the optimizer hooks end the steps, else the loop reads each
    optimizer's update with `record_updates` and calls `step()`, with the FactorAdamW's flag when `given_flag`. Returns
    each record's skip fields and update-size names, and what TensorQuill said."""
    model = _model()
    plain = torch.optim.AdamW(model[0].parameters(), lr=1e-2)
    factor = FactorAdamW(model[2].parameters(), factors=SKIPS)
    optimizers = {"a": plain, "f": factor}
    sink = tensorquill.MemorySink()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=sink, capture="full", every=every, auto_step=auto, updates=True,
                                   update_adapters={FactorAdamW: SkipStepAdamWReader()}, run_id="two")
        for _ in SKIPS:
            model(torch.randn(5, 4, dtype=torch.float64)).square().mean().backward()
            for name in order:
                optimizers[name].step()
                if not auto:
                    session.record_updates(optimizers[name])
            if not auto:
                session.step(skipped=factor.step_skipped if given_flag else None)
            plain.zero_grad()
            factor.zero_grad()
        session.close()
    records = [r for r in sink.records if r.get("seq") is None]
    rows = [(r.get("step_skipped"), r.get("step_skipped_by"), r.get("step_skipped_part"), sorted(r.get("update_rms", {})))
            for r in records]
    return rows, records, [str(w.message) for w in caught if "TensorQuill" in str(w.message)]


@pytest.mark.parametrize("every", [4, 1], ids=["every-4", "every-1"])
@pytest.mark.parametrize("auto", [True, False], ids=["auto", "manual"])
@pytest.mark.parametrize("order", ["fa", "af"], ids=["skipping-one-first", "skipping-one-second"])
def test_beside_an_optimizer_that_applied_its_update_only_the_skipped_ones_sizes_are_left_out(order, auto, every):
    """Two optimizers, one of them reading its own skip flag: on an update it skipped, the step reads skipped by the
    optimizer, one optimizer of the two (`step_skipped_part`, as for a scaler that skipped some optimizers), and keeps
    the sizes of the AdamW, which applied its update; only the skipping one's are left out, nothing is said, and the
    update-spike rule is not made unavailable. The same in either stepping order, with the hooks or the loop ending the
    steps, and with the skip in a block's middle (step 2) or at its end (steps 3 and 7; with `every=1` each step is a
    block's last, so a later optimizer's flag reaches a step already handed to the writer)."""
    rows, records, said = _beside_adamw(order, auto=auto, every=every)
    applied = (False, None, None, ["0.bias", "0.weight", "2.bias", "2.weight"])
    skipped = (True, "optimizer", {"skipped": 1, "of": 2}, ["0.bias", "0.weight"])
    assert rows == [skipped if f == 0.0 else applied for f in SKIPS]
    assert said == [] and [r for r in records if "update_not_read" in r] == []
    evidence = tensorquill.build_evidence(records)
    assert evidence["kind_checks"]["update_spike"]["value"] != "unavailable"
    assert evidence["run_state"]["state"] != "degraded" and evidence["skipped_updates"]["optimizer"] == 3


@pytest.mark.parametrize("order", ["fa", "af"], ids=["skipping-one-first", "skipping-one-second"])
def test_a_flag_given_at_the_step_call_stays_the_whole_steps_verdict(order):
    """The loop gives `step(skipped=)` the skipping optimizer's flag: that is the verdict of the whole step, as the caller
    stated it, so a skipped step has no size of either optimizer and no part."""
    rows, _, said = _beside_adamw(order, auto=False, every=4, given_flag=True)
    applied = (False, None, None, ["0.bias", "0.weight", "2.bias", "2.weight"])
    assert rows == [(True, "optimizer", None, []) if f == 0.0 else applied for f in SKIPS] and said == []


@pytest.mark.parametrize("flag", [True, False], ids=["flag", "no-flag"])
def test_a_factor_neither_0_nor_1_is_not_read_and_says_why(flag):
    """Given at the step call or handed over by the reader, a flag of 0.5 reads skipped with why it was not read."""
    records, _ = _train([1.0, 0.5, 1.0], flag=flag)
    assert "update_rms" in records[0] and "update_rms" in records[2] and "update_rms" not in records[1]
    assert records[1]["step_skipped"] is True and "neither 0 nor 1" in records[1]["step_skipped_not_read"]


def _unknown(what):
    """Makes the optimizer look like another version's, between its step and `record_updates`."""
    def between(optim):
        if what == "a moment under another name":
            for state in optim.state.values():
                state["exp_avg_sq2"] = state.pop("exp_avg_sq")
        elif what == "no step_skipped":
            optim._step_skipped = 0.0
        else:
            del optim.stepfix
    return between


@pytest.mark.parametrize("what, words", [
    ("a moment under another name", "exp_avg, exp_avg_sq2, step"),
    ("no step_skipped", "no 0-d step_skipped tensor"),
    ("no stepfix", "no stepfix bool"),
])
def test_a_state_it_does_not_know_is_not_checked_with_the_reason(what, words):
    """Another version's state is not read and is never recorded as 0: the class is named with what was found."""
    records, _ = _train([1.0], between=_unknown(what), flag=False)
    assert all("update_rms" not in r for r in records)
    said = [r["update_not_read"]["FactorAdamW"] for r in records if "update_not_read" in r]
    assert len(said) == 1 and "SkipStepAdamWReader" in said[0] and words in said[0]


def test_another_optimizer_on_the_same_base_is_not_checked_by_name():
    records, _ = _train([1.0, 0.0, 1.0], optimizer=FactorSign)
    assert all("update_rms" not in r for r in records)
    said = [r["update_not_read"]["FactorSign"] for r in records if "FactorSign" in r.get("update_not_read", {})]
    assert said == ["FactorSign is not Adam or AdamW: the update size is worked out from the two moments Adam keeps "
                    "(exp_avg and exp_avg_sq), which this optimizer does not have"]


def test_a_subclass_that_changes_the_step_is_not_read_with_the_registered_reader():
    records, _ = _train([1.0, 1.0], optimizer=OwnStepAdamW)
    assert all("update_rms" not in r for r in records)
    said = [r["update_not_read"]["OwnStepAdamW"] for r in records if "OwnStepAdamW" in r.get("update_not_read", {})]
    assert said == ["OwnStepAdamW changes the step of FactorAdamW, whose reader was given: give a reader for "
                    "OwnStepAdamW itself"]


def test_on_another_device_than_the_cpu_the_applied_sizes_are_the_weights_change():
    """On CUDA or Apple MPS (float32: MPS has no float64), in float32 the sizes are the weights' change within a
    relative 1e-3, the rounding of the float32 weights it is taken from, and the update skipped has no size."""
    from test_optimizer_skip_flag import _second_device

    device = _second_device()
    model = _model().float().to(device)
    optim = FactorAdamW(model.parameters(), factors=[1.0, 0.0, 1.0, 1.0])
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=2, auto_step=False, updates=True,
                               update_adapters={FactorAdamW: SkipStepAdamWReader()}, run_id="factor")
    truths = []
    for _ in range(4):
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        model(torch.randn(5, 4, device=device)).square().mean().backward()
        optim.step()
        session.record_updates(optim)
        optim.zero_grad()
        session.step(skipped=optim.step_skipped)
        truths.append({name: ((p.detach() - before[name]).cpu().double().norm() / math.sqrt(p.numel())).item()
                       for name, p in model.named_parameters()})
    session.close()
    records = sink.records
    assert "update_rms" not in records[1] and records[1]["step_skipped_by"] == "optimizer"
    for i in (0, 2, 3):
        assert records[i]["update_rms"] == pytest.approx(truths[i], rel=1e-3), i
    assert all("update_not_read" not in r for r in records)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the sync check needs CUDA")
def test_on_cuda_reading_the_update_sizes_makes_no_sync():
    """CUDA's sync-debug mode is "error" around the optimizer's step and `record_updates` from the second update on
    (the first read of a set of positions copies a few integers to the device, which the mode counts), over applied
    and skipped updates; a sync there would leave a parameter without its size."""
    model = _model().float().cuda()
    optim = FactorAdamW(model.parameters(), factors=[1.0, 1.0, 0.0, 1.0, 1.0])
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=8, auto_step=False, updates=True,
                               update_adapters={FactorAdamW: SkipStepAdamWReader()}, run_id="factor")
    x = torch.randn(5, 4, device="cuda")
    for update in range(5):
        model(x).square().mean().backward()
        torch.cuda.set_sync_debug_mode("error" if update else 0)
        try:
            optim.step()
            session.record_updates(optim)
        finally:
            torch.cuda.set_sync_debug_mode(0)
        optim.zero_grad()
        session.step(skipped=optim.step_skipped)
    session.close()
    names = [name for name, _ in model.named_parameters()]
    assert [list(r.get("update_rms", {})) for r in sink.records] == [names, names, [], names, names]
    assert all("update_not_read" not in r for r in sink.records)


@pytest.mark.parametrize("order", ["fa", "af"], ids=["skipping-one-first", "skipping-one-second"])
def test_beside_another_optimizer_the_readers_flag_adds_no_host_read(order):
    """Under automatic steps, with a second FactorAdamW that never skips beside the one that skips at SKIPS, each
    reader's flag is kept with no read of a tensor's value on the host, also when the skipping one steps after the
    other ended the step (`order="af"`) and its flag is added to that step's row: the loop with update sizes makes the
    reads it makes without them (no flush falls inside the counted steps). A plain AdamW would not do here: the
    built-in Adam reading takes the step count from its CPU tensor, a read the counter counts though it is no device
    sync."""
    from test_optimizer_skip_flag import _Syncs

    counts = {}
    for updates in (False, True):
        model = _model()
        plain = FactorAdamW(model[0].parameters(), factors=[1.0] * len(SKIPS))
        factor = FactorAdamW(model[2].parameters(), factors=SKIPS)
        optimizers = {"a": plain, "f": factor}
        session = tensorquill.init(model, sink=tensorquill.MemorySink(), capture="full", every=16, auto_step=True,
                                   updates=updates, run_id="two",
                                   **({"update_adapters": {FactorAdamW: SkipStepAdamWReader()}} if updates else {}))
        with _Syncs() as syncs:
            for _ in SKIPS:
                model(torch.randn(5, 4, dtype=torch.float64)).square().mean().backward()
                for name in order:
                    optimizers[name].step()
                plain.zero_grad()
                factor.zero_grad()
        counts[updates] = syncs.count
        session.close()
    assert counts[True] == counts[False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the sync check needs CUDA")
def test_on_cuda_a_step_that_takes_the_readers_flag_makes_no_sync():
    """As the row above, with the step call given no `skipped=`, so it takes the flag the reader handed over: CUDA's
    sync-debug mode is "error" around the optimizer's step, `record_updates` and `session.step()` from the second
    update on. The records are the row above's, the skipped update's said to be the optimizer's (checked on the CPU on
    Dec 17, 2026, with PyTorch 2.15.0; this row has not run on CUDA)."""
    model = _model().float().cuda()
    optim = FactorAdamW(model.parameters(), factors=[1.0, 1.0, 0.0, 1.0, 1.0])
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=8, auto_step=False, updates=True,
                               update_adapters={FactorAdamW: SkipStepAdamWReader()}, run_id="factor")
    x = torch.randn(5, 4, device="cuda")
    for update in range(5):
        model(x).square().mean().backward()
        torch.cuda.set_sync_debug_mode("error" if update else 0)
        try:
            optim.step()
            session.record_updates(optim)
            session.step()
        finally:
            torch.cuda.set_sync_debug_mode(0)
        optim.zero_grad()
    session.close()
    names = [name for name, _ in model.named_parameters()]
    assert [list(r.get("update_rms", {})) for r in sink.records] == [names, names, [], names, names]
    assert [r.get("step_skipped_by") for r in sink.records] == [None, None, "optimizer", None, None]
    assert all("update_not_read" not in r for r in sink.records)


@pytest.mark.parametrize("auto, given", [(False, True), (False, False), (True, False)],
                         ids=["flag-given-at-the-step", "the-readers-flag", "automatic-steps"])
def test_the_reader_makes_no_host_read(auto, given):
    """Reading the update sizes adds no read of a tensor's value on the host to the loop, whether the step call is
    given the optimizer's flag, takes the one the reader handed over (no `skipped=`), or the steps are automatic (the
    session's flush makes its reads either way; with a flush every 16 steps none falls inside the counted steps)."""
    from test_optimizer_skip_flag import _Syncs

    counts = {}
    for updates in (False, True):
        model = _model()
        optim = FactorAdamW(model.parameters(), factors=SKIPS)
        session = tensorquill.init(model, sink=tensorquill.MemorySink(), capture="full", every=16, auto_step=auto,
                                   updates=updates, run_id="factor",
                                   **({"update_adapters": {FactorAdamW: SkipStepAdamWReader()}} if updates else {}))
        with _Syncs() as syncs:
            for _ in range(len(SKIPS)):
                model(torch.randn(5, 4, dtype=torch.float64)).square().mean().backward()
                optim.step()
                if updates and not auto:
                    session.record_updates(optim)
                optim.zero_grad()
                if not auto:
                    session.step(**({"skipped": optim.step_skipped} if given else {}))
        counts[updates] = syncs.count
        session.close()
    assert counts[True] == counts[False]
