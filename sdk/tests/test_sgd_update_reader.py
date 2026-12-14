"""`capture_updates.SGDReader`: torch.optim.SGD's update size from its group settings (lane update-readers, item 7,
Dec 14, 2026).

Each setting is checked on its own against the update the step applied, measured as the parameter's change: in
float64 to 1e-6 (the formula; the record keeps float32), and in float32 to 2e-4 (the field as a run records it). The settings: plain SGD,
momentum (its first step initialises the buffer with no dampening), dampening, `maximize`, Nesterov, coupled weight
decay, and the pairs that read before the step (decay with Nesterov, decay with momentum); then every dense combination
SGD accepts (sixteen: none, momentum, momentum with dampening or Nesterov, each with and without decay and `maximize`). A sparse gradient and
`fused=True` are not read and are said by name; a step with a closure is not read (the reader reads before the step).
A healthy run has no `update_spike`; the rate times 30 after warm-up is one, at its step.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture_updates as cu
from tensorquill import evidence as ev

CASES = {
    "plain": {},
    "momentum": {"momentum": 0.9},
    "dampening": {"momentum": 0.9, "dampening": 0.3},
    "maximize": {"momentum": 0.9, "maximize": True},
    "nesterov": {"momentum": 0.9, "nesterov": True},
    "coupled decay": {"weight_decay": 0.1},
    "decay with momentum": {"momentum": 0.9, "dampening": 0.3, "weight_decay": 0.1},
    "decay with nesterov": {"momentum": 0.9, "nesterov": True, "weight_decay": 0.1},
    "decay, nesterov, maximize": {"momentum": 0.8, "nesterov": True, "weight_decay": 0.05, "maximize": True},
    "plain, maximize": {"maximize": True},
}
FOREACH = [False, True]


def _grid() -> dict[str, dict]:
    """Every dense combination SGD accepts: momentum or none, dampening (momentum without Nesterov), Nesterov
    (momentum, no dampening), coupled decay and `maximize`: sixteen."""
    kinds = {"no momentum": {}, "momentum": {"momentum": 0.9}, "momentum, dampening": {"momentum": 0.9, "dampening": 0.3},
             "nesterov": {"momentum": 0.9, "nesterov": True}}
    grid = {}
    for kind, base in kinds.items():
        for decay in (0.0, 0.1):
            for maximize in (False, True):
                grid[f"{kind}, decay {decay}, maximize {maximize}"] = {**base, "weight_decay": decay, "maximize": maximize}
    return grid


GRID = _grid()


def _model(dtype=torch.float32) -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 3), nn.Tanh(), nn.Linear(3, 1)).to(dtype)


def _applied(before, model):
    return {name: (torch.linalg.vector_norm((before[name] - p.detach()).double()) / math.sqrt(p.numel())).item()
            for name, p in model.named_parameters()}


def _run(settings, dtype=torch.float32, steps=4, foreach=False, every=1):
    model = _model(dtype)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, foreach=foreach, **settings)
    sink = tensorquill.MemorySink()
    applied = []
    with tensorquill.init(model, sink=sink, every=every, updates=True, weights=False, layers=(),
                          update_adapters={torch.optim.SGD: cu.SGDReader()}):
        for _ in range(steps):
            opt.zero_grad()
            model(torch.randn(8, 4, dtype=dtype)).pow(2).mean().backward()
            before = {name: p.detach().clone() for name, p in model.named_parameters()}
            opt.step()
            applied.append(_applied(before, model))
    return sink.records, applied


@pytest.mark.parametrize("foreach", FOREACH, ids=["for-loop", "foreach"])
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize(("dtype", "rel"), [(torch.float64, 1e-6), (torch.float32, 2e-4)], ids=["float64", "float32"])
def test_each_setting_reads_the_update_the_step_applied(case, foreach, dtype, rel):
    records, applied = _run(CASES[case], dtype=dtype, foreach=foreach)
    assert not any("update_not_read" in r for r in records)
    for record, sizes in zip(records, applied):
        assert record["update_rms"] == pytest.approx(sizes, rel=rel)


@pytest.mark.parametrize("foreach", FOREACH, ids=["for-loop", "foreach"])
@pytest.mark.parametrize("case", GRID)
@pytest.mark.parametrize(("dtype", "rel"), [(torch.float64, 1e-6), (torch.float32, 2e-4)], ids=["float64", "float32"])
def test_every_combination_the_reader_reads_is_the_update_the_step_applied(case, foreach, dtype, rel):
    records, applied = _run(GRID[case], dtype=dtype, foreach=foreach)
    assert len(GRID) == 16
    assert not any("update_not_read" in r for r in records)
    for record, sizes in zip(records, applied):
        assert record["update_rms"] == pytest.approx(sizes, rel=rel)


def _closure_grad_norms(foreach):
    torch.manual_seed(0)
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, nesterov=True, foreach=foreach)
    sink, formed, x = tensorquill.MemorySink(), [], torch.randn(8, 4)
    with tensorquill.init(model, sink=sink, weights=False, layers=()):
        for _ in range(3):
            def closure():
                opt.zero_grad()
                loss = model(x).pow(2).mean()
                loss.backward()
                formed.append({name: p.grad.norm().item() for name, p in model.named_parameters()})
                return loss

            opt.step(closure)
    return [r["grad_norms"] for r in sink.records], formed


def test_under_a_closure_the_for_loop_nesterov_step_leaves_the_gradient_norms_as_formed():
    recorded, formed = _closure_grad_norms(False)
    for got, want in zip(recorded, formed):
        assert got == pytest.approx(want, rel=1e-5)


@pytest.mark.xfail(strict=True, reason="open, found by the update-reader lane on Dec 14, 2026: under step(closure) "
                                       "the gradient is read after the step, and PyTorch's foreach Nesterov step has "
                                       "added momentum * buf into p.grad in place by then (1.9 times the gradient on "
                                       "the first step)")
def test_under_a_closure_the_foreach_nesterov_step_leaves_the_gradient_norms_as_formed():
    recorded, formed = _closure_grad_norms(True)
    for got, want in zip(recorded, formed):
        assert got == pytest.approx(want, rel=1e-5)


def test_the_rate_is_the_groups_on_the_step_it_was_applied():
    model = _model()
    opt = torch.optim.SGD([{"params": model[0].parameters(), "lr": 0.05}, {"params": model[2].parameters(), "lr": 0.2}],
                          lr=0.1, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    sink = tensorquill.MemorySink()
    applied = []
    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(),
                          update_adapters={opt: cu.SGDReader()}):
        for _ in range(4):
            opt.zero_grad()
            model(torch.randn(8, 4)).pow(2).mean().backward()
            before = {name: p.detach().clone() for name, p in model.named_parameters()}
            opt.step()
            scheduler.step()
            applied.append(_applied(before, model))
    for record, sizes in zip(sink.records, applied):
        assert record["update_rms"] == pytest.approx(sizes, rel=2e-4)


def test_a_sparse_gradient_is_said_and_the_dense_parameters_are_read():
    torch.manual_seed(0)
    embed, head = nn.Embedding(10, 4, sparse=True), nn.Linear(4, 1)
    model = nn.ModuleDict({"embed": embed, "head": head})
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(),
                          update_adapters={opt: cu.SGDReader()}):
        for _ in range(2):
            opt.zero_grad()
            head(embed(torch.tensor([1, 2, 3]))).sum().backward()
            opt.step()
    assert all(sorted(r["update_rms"]) == ["head.bias", "head.weight"] for r in sink.records)
    assert sink.records[0]["update_not_read"] == {"SGD": cu.SGD_REASONS["sparse"].format(name=(10, 4))}


def test_fused_sgd_is_said_and_not_read():
    model = _model()
    try:
        opt = torch.optim.SGD(model.parameters(), lr=0.1, fused=True)
        model(torch.randn(8, 4)).sum().backward()
        opt.step()
    except (RuntimeError, ValueError, TypeError) as error:
        pytest.skip(f"fused SGD does not run on the CPU in this PyTorch: {type(error).__name__}")
    records, _ = _run({"fused": True}, steps=2)
    assert all("update_rms" not in r for r in records)
    assert records[0]["update_not_read"] == {"SGD": cu.SGD_REASONS["fused"]}


def test_a_step_with_a_closure_is_not_read_and_said():
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    sink = tensorquill.MemorySink()

    def closure():
        opt.zero_grad()
        loss = model(torch.randn(8, 4)).pow(2).mean()
        loss.backward()
        return loss

    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(),
                          update_adapters={opt: cu.SGDReader()}):
        for _ in range(2):
            opt.step(closure)
    assert all("update_rms" not in r for r in sink.records)
    assert sink.records[0]["update_not_read"] == {"SGD": cu.REASONS["closure"]}


def test_a_complex_parameter_counts_its_real_view():
    torch.manual_seed(0)
    weight = nn.Parameter(torch.randn(3, 2, dtype=torch.complex64))
    model = nn.Module()
    model.weight = weight
    opt = torch.optim.SGD([weight], lr=0.05, momentum=0.9, weight_decay=0.1, nesterov=True)
    sink = tensorquill.MemorySink()
    applied = []
    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(),
                          update_adapters={opt: cu.SGDReader()}):
        for _ in range(3):
            opt.zero_grad()
            (weight.abs() ** 2).sum().backward()
            before = torch.view_as_real(weight.detach().clone())
            opt.step()
            change = before - torch.view_as_real(weight.detach())
            applied.append((torch.linalg.vector_norm(change.double()) / math.sqrt(change.numel())).item())
    assert [r["update_rms"]["weight"] for r in sink.records] == pytest.approx(applied, rel=2e-4)


def _long_run(spike_at=None, factor=30.0):
    """`2 * UPDATE_WINDOW + 8` steps, so that the window of changes the rule compares with holds settled steps only: the
    first hundred steps of this toy move its update size by about as much as the jump (seen here, Dec 14, 2026)."""
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.02, momentum=0.9, weight_decay=1e-3)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=8, updates=True, weights=False, layers=(),
                          update_adapters={torch.optim.SGD: cu.SGDReader()}):
        torch.manual_seed(1)
        for step in range(2 * ev.UPDATE_WINDOW + 8):
            for group in opt.param_groups:
                group["lr"] = 0.02 * (factor if step == spike_at else 1.0)
            opt.zero_grad()
            model(torch.randn(16, 4)).pow(2).mean().backward()
            opt.step()
    return tensorquill.build_evidence(sink.records)


def test_a_healthy_run_has_no_update_spike():
    evidence = _long_run()
    check = evidence["kind_checks"]["update_spike"]
    assert (check["value"], check["enough_history"]) == ("checked", True)
    assert [i for i in evidence["incidents"] if i["kind"] == "update_spike"] == []


def test_the_rate_times_30_after_warm_up_is_an_update_spike_at_its_step():
    at = 2 * ev.UPDATE_WINDOW + 4
    found = [i for i in _long_run(spike_at=at)["incidents"] if i["kind"] == "update_spike"]
    assert [(i["step"], i["class"]) for i in found] == [(at, "anomaly")]
