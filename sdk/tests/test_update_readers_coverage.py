"""Coverage of the update size with readers, before the run and in it (lane update-readers, Dec 14, 2026).

`scan(..., update_readers=)` answers, from the session's own resolver and without calling a reader or taking a step,
which reader each optimizer would be read with, or why none, and the run then agrees with it. The evidence of a run
read through readers (joined reasons, stale buffers, scaler skips, a mixed run) is the same fed to `RankJudge` record
by record as from `build_evidence`.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture_updates as cu
from tensorquill import evidence as ev
from tensorquill.preflight import UPDATE_READER_NOT_PROOF, scan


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


class Declares(Plain):
    calls = 0

    def tensorquill_updates(self):
        type(self).calls += 1
        return grad_rms(self)


class StepsOwn(Declares):
    @torch.no_grad()
    def step(self, closure=None):
        return super().step(closure)


class Counted(Plain):
    looked = 0

    @property
    def tensorquill_updates(self):
        type(self).looked += 1
        return grad_rms


def grad_rms(optimizer):
    return {p: p.grad.norm() * (group["lr"] / math.sqrt(p.numel()))
            for group in optimizer.param_groups for p in group["params"] if p.grad is not None}


def _finding(model, optimizers, readers):
    found = [f for f in scan(model, optimizers, update_readers=readers) if f["check"] == "update_reader"]
    assert len(found) == 1
    return found[0]


def _reason_in_run(make, readers=None, steps=2):
    model = _model()
    opt = make(model.parameters())
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(),
                          update_readers=readers(opt) if readers else None):
        for _ in range(steps):
            opt.zero_grad()
            model(torch.randn(8, 4)).pow(2).mean().backward()
            opt.step()
    said = next((r["update_not_read"] for r in sink.records if "update_not_read" in r), {})
    return said, sink.records


def test_without_update_readers_scan_says_nothing_new():
    model = _model()
    checks = [f["check"] for f in scan(model, torch.optim.SGD(model.parameters(), lr=0.1))]
    assert "update_reader" not in checks


@pytest.mark.parametrize(("make", "readers", "status", "said"), [
    (lambda p: torch.optim.AdamW(p), None, "ok", "optimizers[0] (AdamW): Adam's own reading"),
    (lambda p: Plain(p), lambda o: {o: grad_rms}, "ok", "optimizers[0] (Plain): the reader given in update_readers"),
    (lambda p: Plain(p), lambda o: {Plain: grad_rms}, "ok", "optimizers[0] (Plain): the reader given in update_readers"),
    (lambda p: Declares(p), None, "ok", "optimizers[0] (Declares): its own tensorquill_updates()"),
], ids=["built-in", "instance", "type", "declared"])
def test_a_reader_found_reads_ok_and_says_it_is_not_proof(make, readers, status, said):
    model = _model()
    opt = make(model.parameters())
    Declares.calls = 0
    found = _finding(model, opt, readers(opt) if readers else {})
    assert (found["class"], found["status"], found["names"]) == ("observation", status, [])
    assert found["why"] == f"{said}; {UPDATE_READER_NOT_PROOF}"
    assert Declares.calls == 0


@pytest.mark.parametrize(("make", "readers"), [
    (lambda p: torch.optim.SGD(p, lr=0.1), None),
    (lambda p: StepsOwn(p), None),
    (lambda p: StepsOwn(p), lambda o: {Plain: grad_rms}),
    (lambda p: torch.optim.NAdam(p), None),
], ids=["no reader", "declared, step changed below", "type reader, step changed below", "keeps the moments"])
def test_an_optimizer_with_no_reader_is_found_with_the_reason_the_run_gives(make, readers):
    model = _model()
    opt = make(model.parameters())
    found = _finding(model, opt, readers(opt) if readers else {})
    said, _ = _reason_in_run(make, readers)
    (name, reason), = said.items()
    label = f"optimizers[0] ({name})"
    assert (found["status"], found["names"]) == ("found", [label])
    assert found["why"].startswith(f"{label}: no reader, {reason}")


def test_two_unrelated_registered_types_are_found_ambiguous():
    class A(Plain):
        pass

    class B(Plain):
        pass

    class AB(A, B):
        pass

    model = _model()
    found = _finding(model, AB(model.parameters()), {A: grad_rms, B: grad_rms})
    assert found["status"] == "found" and "AB is an instance of A, B, each given a reader in update_readers" in found["why"]


def test_an_optimizer_that_keeps_the_moments_only_in_its_state_is_said_so_before_its_first_step():
    from test_update_readers_reasons import HalfAdam

    model = _model()
    opt = HalfAdam([model[0].weight, model[0].bias], [model[2].weight, model[2].bias])
    found = _finding(model, opt, {})
    assert found["why"].endswith("(said before its first step: one that keeps exp_avg and exp_avg_sq in its state is told "
                                 f"so once it has stepped); {UPDATE_READER_NOT_PROOF}")


def test_no_optimizer_given_is_not_checked_and_bad_adapters_are_found():
    model = _model()
    assert _finding(model, None, {})["status"] == "not_checked"
    bad = _finding(model, Plain(model.parameters()), {"Plain": grad_rms})
    assert bad["status"] == "found" and bad["why"].startswith("init would refuse update_readers: ")


def test_scan_runs_no_reader_and_no_property_of_the_optimizer():
    model = _model()
    Counted.looked, Declares.calls = 0, 0
    called = []
    _finding(model, [Counted(model.parameters()), Declares(model.parameters())], {})
    _finding(model, Plain(model.parameters()), {Plain: lambda o: called.append(o)})
    assert (Counted.looked, Declares.calls, called) == (0, 0, [])


def _judged_both_ways(records):
    judge = ev.RankJudge()
    for record in records:
        judge.feed([record])
    return judge.evidence(), tensorquill.build_evidence(records)


def _joined_run():
    from test_update_readers_reasons import _changing_reader, _plan_two_kinds

    return _reason_in_run(lambda p: Plain(p), lambda o: {o: _changing_reader(_plan_two_kinds)}, steps=6)[1]


def _skipped_run():
    from test_update_readers_reasons import _amp_run

    return _amp_run(overflow_at={ev.UPDATE_WINDOW + 1})


def _stale_run():
    from test_update_readers_reasons import _amp_run

    return _amp_run(unwritten={ev.UPDATE_WINDOW + 1})


def _mixed_run():
    model = _model()
    first = Plain([model[0].weight, model[0].bias])
    second = torch.optim.SGD([model[2].weight, model[2].bias], lr=0.1)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=3, updates=True, weights=False, layers=(),
                          update_readers={first: grad_rms}):
        for _ in range(ev.UPDATE_WINDOW + 4):
            first.zero_grad()
            second.zero_grad()
            model(torch.randn(8, 4)).pow(2).mean().backward()
            first.step()
            second.step()
    return sink.records


@pytest.mark.parametrize("run", [_joined_run, _skipped_run, _stale_run, _mixed_run],
                         ids=["joined reasons", "scaler skip", "stale buffer", "mixed"])
def test_the_judge_fed_record_by_record_gives_the_evidence_of_build_evidence(run):
    records = run()
    fed, built = _judged_both_ways(records)
    assert fed == built
    assert fed["kind_checks"]["update_spike"]["value"] in ("checked", "unavailable")


def test_a_mixed_run_reads_unavailable_names_the_unread_optimizer_and_counts_its_measured_records():
    evidence = tensorquill.build_evidence(_mixed_run())
    check = evidence["kind_checks"]["update_spike"]
    entry = next(n for n in evidence["not_checked"] if n["check"] == "update_size")
    assert check["value"] == "unavailable" and check["records"] == ev.UPDATE_WINDOW + 4
    assert entry["optimizers"] == ["SGD"] and entry["reason"].startswith("SGD: SGD is not Adam or AdamW")


def test_scan_refuses_the_old_name_as_an_invented_keyword():
    model = _model()
    said = {}
    for name in ("update_adapters", "made_up_option"):
        with pytest.raises(TypeError) as raised:
            scan(model, Plain(model.parameters()), **{name: {}})
        assert f"'{name}'" in str(raised.value)
        said[name] = (type(raised.value), str(raised.value).partition(f"'{name}'")[0])
    assert said["update_adapters"] == said["made_up_option"]
