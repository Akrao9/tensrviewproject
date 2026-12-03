"""A gradient cleared or moved before the capture reads it is said, not passed over.

A framework that adds each parameter's `.grad` into a tensor of its own after backward and sets `.grad`
to None leaves no gradient at the optimizer step, and a loop that calls `session.step()` after
`zero_grad()` leaves the same. The capture then has no gradient norm for those parameters, and before
this rule nothing said so: `grad_spike` read "checked" or "not configured" and the run healthy. A
weight that changed between two weight checks with no gradient at any step between them is now named
under `grads_not_read`, so `grad_spike` reads unavailable and the run degraded; a parameter unused in
the forward or frozen, whose weight a torch optimizer leaves as it was, is not named. The stand-in here
moves `.grad` with a post-accumulate hook on the parameter into `moved_grad`, an attribute the capture
does not read, and steps on it. Megatron-LM's `main_grad`, which the capture does read, is held by
`test_gradient_read_from_main_grad.py`.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill.evidence import build_evidence

STEPS = 16  # weight checks at steps 3, 7, 11 and 15 with weights=4: the first compares nothing


class MovedGradSGD(torch.optim.Optimizer):
    """Plain SGD on `moved_grad` where `.grad` is gone."""

    def __init__(self, params, lr: float = 1e-2) -> None:
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):  # noqa: ANN001
        for group in self.param_groups:
            for p in group["params"]:
                source = p.grad if p.grad is not None else getattr(p, "moved_grad", None)
                if source is not None:
                    p.add_(source, alpha=-group["lr"])


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a, self.b, self.c = nn.Linear(4, 8), nn.Linear(8, 8), nn.Linear(8, 2)
        self.unused = nn.Linear(2, 2)  # never called in forward: no gradient, for a normal reason

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c(torch.relu(self.b(torch.relu(self.a(x)))))


def _move_off(params) -> None:  # noqa: ANN001
    for p in params:
        p.moved_grad = torch.zeros_like(p)

        def hook(param: torch.Tensor) -> None:
            param.moved_grad.add_(param.grad)
            param.grad = None

        p.register_post_accumulate_grad_hook(hook)


def _train(model: Net, *, auto_step: bool, clear_first: bool = False, **kwargs) -> list[dict]:
    torch.manual_seed(1)
    opt = MovedGradSGD([p for p in model.parameters() if p.requires_grad])
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, auto_step=auto_step,
                               heartbeat_seconds=None, **kwargs)
    for _ in range(STEPS):
        model(torch.randn(8, 4)).pow(2).mean().backward()
        if not auto_step and not clear_first:
            session.step()
        opt.step()
        opt.zero_grad()
        if not auto_step and clear_first:
            session.step()  # after zero_grad(): no gradient is left to read
        for p in model.parameters():
            if hasattr(p, "moved_grad"):
                p.moved_grad.zero_()
    session.close()
    return [r for r in sink.records if "step" in r]


def _said(records: list[dict]) -> dict[str, tuple[int, str]]:
    said: dict[str, tuple[int, str]] = {}
    for record in records:
        for name, why in (record.get("grads_not_read") or {}).items():
            assert name not in said, f"{name} said twice"
            said[name] = (record["step"], why)
    return said


def _net() -> Net:
    torch.manual_seed(0)
    return Net()


TRAINED = ["a.weight", "a.bias", "b.weight", "b.bias", "c.weight", "c.bias"]


@pytest.mark.parametrize("auto_step", [True, False])
def test_every_gradient_moved_off_is_said_and_degrades_the_run(auto_step):
    model = _net()
    _move_off([p for name, p in model.named_parameters() if not name.startswith("unused")])
    records = _train(model, auto_step=auto_step)
    assert all(r["grad_norm"] is None and r["grad_norms"] == {} for r in records)
    said = _said(records)
    assert sorted(said) == sorted(TRAINED)  # the unused layer is not named
    assert {step for step, _ in said.values()} == {7}  # the second weight check, the first that compares
    assert all(why == "weight changed with no gradient read at steps 4 to 7 (cleared or moved first)"
               for _, why in said.values())
    evidence = build_evidence(records)
    checks = evidence["kind_checks"]
    assert checks["grad_spike"]["value"] == "unavailable"
    assert checks["grad_spike"]["check"] == "gradients"
    assert sorted(checks["stalled_weights"]["parameters_not_judged"]) == sorted(TRAINED)
    assert evidence["run_state"]["state"] == "degraded"


def test_some_gradients_moved_off_names_only_those():
    model = _net()
    _move_off(model.b.parameters())
    records = _train(model, auto_step=True)
    assert set(records[-1]["grad_norms"]) == {"a.weight", "a.bias", "c.weight", "c.bias"}
    assert sorted(_said(records)) == ["b.bias", "b.weight"]
    evidence = build_evidence(records)
    assert evidence["kind_checks"]["grad_spike"]["value"] == "unavailable"
    assert evidence["kind_checks"]["stalled_weights"]["parameters_not_judged"] == ["b.bias", "b.weight"]
    assert evidence["run_state"]["state"] == "degraded"


@pytest.mark.parametrize("auto_step", [True, False])
def test_unused_and_frozen_parameters_are_not_named(auto_step):
    model = _net()
    for p in model.b.parameters():
        p.requires_grad_(False)
    records = _train(model, auto_step=auto_step)
    assert any("weights_unchanged" in r and "unused.weight" in r["weights_unchanged"] for r in records)
    assert _said(records) == {}
    evidence = build_evidence(records)
    assert evidence["kind_checks"]["grad_spike"]["value"] == "checked"
    assert evidence["run_state"]["state"] == "healthy"


def test_session_step_after_zero_grad_is_said():
    records = _train(_net(), auto_step=False, clear_first=True)
    assert all(r["grad_norms"] == {} for r in records)
    assert sorted(_said(records)) == sorted(TRAINED)
    assert build_evidence(records)["kind_checks"]["grad_spike"]["value"] == "unavailable"


def test_gradients_read_on_some_steps_only_judge_nothing():
    # grads=2 reads gradients on every second step (and at each weight check): a gradient there on a
    # step not read could have moved the weight, so no interval is judged.
    model = _net()
    _move_off(model.b.parameters())
    records = _train(model, auto_step=True, grads=2)
    assert _said(records) == {}
