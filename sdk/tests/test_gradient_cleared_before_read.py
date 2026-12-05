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
from torch.optim.optimizer import register_optimizer_step_pre_hook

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
    # The stepping optimizer is known to hold them: with automatic steps, and with auto_step=False too, where the
    # global optimizer hooks still see it step (Dec 5, 2026; before, nothing said which it held).
    why = "weight changed, but no gradient was there when gradients were read at steps 4 to 7"
    assert all(text == why for _, text in said.values())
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


# The job's own changes to a weight that gets no gradient: none is a gradient lost, so none is named and the
# run reads healthy. Each trains with automatic steps and a stock torch optimizer, the way such a loop is
# usually written. A weight no stepping optimizer holds is not named (the EMA target, the averaged copy);
# nor is one only the optimizer that ends each step holds when its step is PyTorch's (the codebook in
# model.parameters(), the unused layer decayed by hand or loaded mid-run), since gradients are read at
# that step and PyTorch's step leaves a weight with no .grad alone.


def _run_own_loop(model: nn.Module, opt: torch.optim.Optimizer, after_step, *, steps: int = STEPS,  # noqa: ANN001
                  auto_step: bool = True) -> list[dict]:
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, auto_step=auto_step,
                               heartbeat_seconds=None)
    torch.manual_seed(1)
    for step in range(steps):
        model(torch.randn(8, 4)).pow(2).mean().backward()
        opt.step()
        if not auto_step:
            session.step()
        opt.zero_grad()
        with torch.no_grad():
            after_step(step)
    session.close()
    return [r for r in sink.records if "step" in r]


def _healthy_and_unnamed(records: list[dict]) -> None:
    assert _said(records) == {}
    evidence = build_evidence(records)
    assert evidence["kind_checks"]["grad_spike"]["value"] == "checked"
    assert evidence["run_state"]["state"] == "healthy"


class Online(nn.Module):
    """An online network and an EMA target of it with requires_grad left on (BYOL, MoCo)."""

    def __init__(self) -> None:
        super().__init__()
        self.online = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
        self.target = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.online(x)


def test_an_ema_target_is_not_named():
    torch.manual_seed(0)
    model = Online()
    opt = torch.optim.SGD(model.online.parameters(), lr=1e-2)

    def ema(step: int) -> None:
        for t, o in zip(model.target.parameters(), model.online.parameters()):
            t.lerp_(o, 0.01)

    _healthy_and_unnamed(_run_own_loop(model, opt, ema))


def test_an_averaged_model_held_as_a_submodule_is_not_named():
    class WithAverage(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
            self.average = torch.optim.swa_utils.AveragedModel(self.net)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    torch.manual_seed(0)
    model = WithAverage()
    opt = torch.optim.SGD(model.net.parameters(), lr=1e-2)
    _healthy_and_unnamed(_run_own_loop(model, opt, lambda step: model.average.update_parameters(model.net)))


class Quantizer(nn.Module):
    """A codebook updated by EMA, the output passed straight through, so the codebook gets no gradient."""

    def __init__(self) -> None:
        super().__init__()
        self.encode, self.decode = nn.Linear(4, 3), nn.Linear(3, 2)
        self.codebook = nn.Embedding(5, 3)
        self.last: tuple[torch.Tensor, torch.Tensor] | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        index = torch.cdist(z.detach(), self.codebook.weight.detach()).argmin(dim=1)
        self.last = (z.detach(), index)
        return self.decode(z + (self.codebook(index) - z).detach())


def test_an_ema_codebook_is_not_named():
    torch.manual_seed(0)
    model = Quantizer()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)  # the codebook too, as model.parameters() gives it

    def ema(step: int) -> None:
        z, index = model.last
        for code in index.unique():
            model.codebook.weight[code].lerp_(z[index == code].mean(dim=0), 0.1)

    _healthy_and_unnamed(_run_own_loop(model, opt, ema))


def test_weight_decay_by_hand_on_unused_parameters_is_not_named():
    model = _net()
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    _healthy_and_unnamed(_run_own_loop(model, opt, lambda step: [p.mul_(0.99) for p in model.unused.parameters()]))


def test_an_ema_target_without_automatic_steps_is_not_named():
    # auto_step=False: the global optimizer hooks still see the optimizer step, so which parameters it holds is
    # known and the target, which it does not hold, is not named (Dec 5, 2026; before, it was named as not known).
    # A stepper whose step fires no hook, given to init or not, is held by test_gradients_read_at_each_optimizers_step.
    torch.manual_seed(0)
    model = Online()
    opt = torch.optim.SGD(model.online.parameters(), lr=1e-2)

    def ema(step: int) -> None:
        for t, o in zip(model.target.parameters(), model.online.parameters()):
            t.lerp_(o, 0.01)

    _healthy_and_unnamed(_run_own_loop(model, opt, ema, auto_step=False))


def test_a_weight_changed_by_hand_under_a_step_of_its_own_is_named():
    # The optimizer's step is not PyTorch's: it could read the gradient from elsewhere, so a weight it holds
    # that changed with no gradient read is named, the unused layer decayed by hand included.
    model = _net()
    opt = MovedGradSGD(model.parameters())
    records = _run_own_loop(model, opt, lambda step: [p.mul_(0.99) for p in model.unused.parameters()])
    assert sorted(_said(records)) == ["unused.bias", "unused.weight"]


def test_a_state_loaded_mid_run_that_changes_an_unused_parameter_is_not_named():
    model = _net()
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)

    def load(step: int) -> None:
        if step == 9:
            state = {k: v.clone() for k, v in model.state_dict().items()}
            state["unused.weight"] += 1.0
            model.load_state_dict(state)

    _healthy_and_unnamed(_run_own_loop(model, opt, load))


class Gan(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.generator = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 4))
        self.critic = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))


GENERATOR = ["generator.0.bias", "generator.0.weight", "generator.2.bias", "generator.2.weight"]


def _gan(n_critic: int, iterations: int) -> list[dict]:
    """The critic's optimizer steps first, so its step ends each step and gradients are read there; the
    generator's optimizer steps after it and its loop clears the generator's gradients before the next."""
    torch.manual_seed(0)
    model = Gan()
    o_critic = torch.optim.Adam(model.critic.parameters(), lr=1e-3)
    o_generator = torch.optim.Adam(model.generator.parameters(), lr=1e-3)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None)
    torch.manual_seed(1)
    for _ in range(iterations):
        for _ in range(n_critic):
            fake = model.generator(torch.randn(8, 2)).detach()
            (model.critic(fake).mean() - model.critic(torch.randn(8, 4)).mean()).backward()
            o_critic.step()
            o_critic.zero_grad()
        (-model.critic(model.generator(torch.randn(8, 2))).mean()).backward()
        o_generator.step()
        o_generator.zero_grad()
        o_critic.zero_grad()
    session.close()
    return [r for r in sink.records if "step" in r]


@pytest.mark.parametrize(("n_critic", "iterations"), [(1, STEPS), (5, 4)])
def test_a_gan_generator_stepped_after_the_lead_is_read_at_its_step(n_critic, iterations):
    # The generator's optimizer is not the one whose step ends each step. Before Dec 5, 2026 its parameters had
    # no gradient when gradients were read, at the critic's step, and were named. Now each optimizer's parameters
    # are read at its own step, so the generator's are read and nothing is named; the norms themselves are held by
    # test_gradients_read_at_each_optimizers_step.
    records = _gan(n_critic, iterations)
    assert any(set(GENERATOR) <= set(r["grad_norms"]) for r in records)
    _healthy_and_unnamed(records)


def test_a_layer_two_optimizers_share_is_read_at_each_of_their_steps():
    # The shared layer b is held by both optimizers. Each clears its gradients after its step, so each step
    # after a backward ends a step of its own and gradients are read there: nothing goes unread or is named.
    model = _net()
    first = torch.optim.SGD([*model.a.parameters(), *model.b.parameters()], lr=1e-2)
    second = torch.optim.SGD([*model.b.parameters(), *model.c.parameters()], lr=1e-2)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None)
    torch.manual_seed(1)
    for _ in range(STEPS):
        model.b(torch.relu(model.a(torch.randn(8, 4)))).pow(2).mean().backward()
        first.step()
        first.zero_grad()
        model.c(torch.relu(model.b(torch.randn(8, 8)))).pow(2).mean().backward()
        second.step()
        second.zero_grad()
    session.close()
    _healthy_and_unnamed([r for r in sink.records if "step" in r])


def test_a_lead_replaced_between_checks_exempts_nothing():
    # Gradients are moved off throughout. Steps 0 to 5 step on them with a step of its own; from step 6 a
    # PyTorch optimizer, made anew, ends the steps and, finding no .grad, leaves the weights alone. The
    # weights changed at steps 4 and 5 with their gradients unread, so they are named at the check at step 7,
    # though the optimizer there is PyTorch's: the one at the check before was not.
    model = _net()
    trained = [p for name, p in model.named_parameters() if not name.startswith("unused")]
    _move_off(trained)
    opt = MovedGradSGD(trained)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None)
    torch.manual_seed(1)
    for step in range(STEPS):
        if step == 6:
            opt = torch.optim.SGD(trained, lr=1e-2)
        model(torch.randn(8, 4)).pow(2).mean().backward()
        opt.step()
        opt.zero_grad()
        for p in trained:
            p.moved_grad.zero_()
    session.close()
    said = _said([r for r in sink.records if "step" in r])
    assert sorted(said) == sorted(TRAINED)
    assert {step for step, _ in said.values()} == {7}


def test_a_pytorch_optimizer_made_anew_mid_run_still_exempts_its_weights():
    # Both optimizers step with PyTorch's own step, so the unused layer decayed by hand is not named across
    # the change.
    model = _net()
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None)
    torch.manual_seed(1)
    for step in range(STEPS):
        if step == 6:
            opt = torch.optim.SGD(model.parameters(), lr=1e-2)
        model(torch.randn(8, 4)).pow(2).mean().backward()
        opt.step()
        opt.zero_grad()
        with torch.no_grad():
            for p in model.unused.parameters():
                p.mul_(0.99)
    session.close()
    _healthy_and_unnamed([r for r in sink.records if "step" in r])


def test_a_weight_the_ending_optimizer_shares_with_another_is_read_at_the_other_s_step():
    # ends_step=second: the second optimizer's step ends each step. The first steps a and b and clears their
    # gradients before that. Before Dec 5, 2026 gradients were read only at the second's step, where a and b had
    # none, and both were named. Now the first's parameters are read at its own step, so a and b are read there;
    # b, which had no gradient at the second's step, keeps the first's read, and nothing is named.
    model = _net()
    first = torch.optim.SGD([*model.a.parameters(), *model.b.parameters()], lr=1e-2)
    second = torch.optim.SGD([*model.b.parameters(), *model.c.parameters()], lr=1e-2)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None,
                               ends_step=second)
    torch.manual_seed(1)
    for _ in range(STEPS):
        model.b(torch.relu(model.a(torch.randn(8, 4)))).pow(2).mean().backward()
        first.step()
        first.zero_grad()
        model.c(torch.randn(8, 8)).pow(2).mean().backward()
        second.step()
        second.zero_grad()
    session.close()
    records = [r for r in sink.records if "step" in r]
    assert all({"a.weight", "a.bias", "b.weight", "b.bias", "c.weight", "c.bias"} <= set(r["grad_norms"]) for r in records)
    _healthy_and_unnamed(records)


class MixedNet(nn.Module):
    """Two bfloat16 layers around a float32 LayerNorm."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.b = nn.Linear(4, 8).to(torch.bfloat16), nn.Linear(8, 2).to(torch.bfloat16)
        self.norm = nn.LayerNorm(8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(self.norm(self.a(x.to(torch.bfloat16)).float()).to(torch.bfloat16)).float()


def test_weights_stepped_through_master_copies_outside_the_model_are_named():
    # Mixed precision by hand: one AdamW holds the LayerNorm's float32 weights and float32 master copies of the
    # bfloat16 weights, which are not the model's parameters. Each bfloat16 .grad is moved to its master before
    # the step and the weights are copied back from the masters. The bfloat16 weights are held by no optimizer,
    # but their gradients went unread: they are named, saying who holds them is not known.
    torch.manual_seed(0)
    model = MixedNet()
    sixteen = [p for p in model.parameters() if p.dtype == torch.bfloat16]
    masters = [p.detach().float().requires_grad_() for p in sixteen]
    opt = torch.optim.AdamW([*model.norm.parameters(), *masters], lr=1e-2)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None)
    torch.manual_seed(1)
    for _ in range(STEPS):
        model(torch.randn(8, 4)).pow(2).mean().backward()
        for p, master in zip(sixteen, masters):
            master.grad = p.grad.float()
            p.grad = None
        opt.step()
        opt.zero_grad()
        with torch.no_grad():
            for p, master in zip(sixteen, masters):
                p.copy_(master)
    session.close()
    records = [r for r in sink.records if "step" in r]
    said = _said(records)
    assert sorted(said) == ["a.bias", "a.weight", "b.bias", "b.weight"]
    assert all(why.endswith("whether an optimizer holds it is not known (an optimizer that stepped holds tensors "
                            "that are not this model's parameters), so it may have been changed outside an optimizer")
               for _, why in said.values())
    evidence = build_evidence(records)
    assert evidence["kind_checks"]["grad_spike"]["value"] == "unavailable"
    assert evidence["run_state"]["state"] == "degraded"



@pytest.mark.parametrize("auto_step", [True, False])
def test_ownership_is_not_known_where_the_optimizer_also_holds_master_copies(auto_step):
    # The optimizer holds the LayerNorm's weights and float32 copies of the bfloat16 ones. A bfloat16 weight is
    # stepped through its copy, so "no optimizer holds it" would be false: whether one holds it is not known,
    # with automatic steps and with auto_step=False (where the optimizer hooks see it step since Dec 5, 2026).
    torch.manual_seed(0)
    model = MixedNet()
    sixteen = [p for p in model.parameters() if p.dtype == torch.bfloat16]
    masters = [p.detach().float().requires_grad_() for p in sixteen]
    opt = torch.optim.AdamW([*model.norm.parameters(), *masters], lr=1e-2)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None,
                               auto_step=auto_step)
    torch.manual_seed(1)
    for _ in range(8):
        model(torch.randn(8, 4)).pow(2).mean().backward()
        for p, master in zip(sixteen, masters):
            master.grad = p.grad.float()
        opt.step()
        if not auto_step:
            session.step()
        opt.zero_grad()
        for p in sixteen:
            p.grad = None
        with torch.no_grad():
            for p, master in zip(sixteen, masters):
                p.copy_(master)
    session.close()
    ownership = [r["optimizer_ownership"] for r in sink.records if "optimizer_ownership" in r]
    assert ownership and all(o["state"] == "unknown" for o in ownership), ownership
    assert all("not this model's parameters" in o["reason"] for o in ownership)


def _given_back(how: str) -> list[dict]:
    """Each .grad is moved off after backward and set again between the session's read and the step: by the
    optimizer's own step pre-hook, or a global step pre-hook registered after the session's. A PyTorch SGD
    steps on it, so every weight moves on a gradient never read."""
    model = _net()
    trained = [p for name, p in model.named_parameters() if not name.startswith("unused")]
    _move_off(trained)
    opt = torch.optim.SGD(trained, lr=1e-2)

    def give_back(*_args) -> None:  # noqa: ANN002
        for p in trained:
            p.grad = p.moved_grad.clone()

    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None)
    handle = None
    if how == "instance hook":
        opt.register_step_pre_hook(give_back)
    elif how == "global hook":
        handle = register_optimizer_step_pre_hook(give_back)
    torch.manual_seed(1)
    try:
        for _ in range(STEPS):
            model(torch.randn(8, 4)).pow(2).mean().backward()
            opt.step()
            opt.zero_grad()
            for p in trained:
                p.moved_grad.zero_()
    finally:
        if handle is not None:
            handle.remove()
        session.close()
    return [r for r in sink.records if "step" in r]


@pytest.mark.parametrize("how", ["instance hook", "global hook"])
def test_a_gradient_given_back_after_the_read_is_named(how):
    records = _given_back(how)
    assert all(r["grad_norms"] == {} for r in records)
    assert sorted(_said(records)) == sorted(TRAINED)
    evidence = build_evidence(records)
    assert evidence["kind_checks"]["grad_spike"]["value"] == "unavailable"
    assert evidence["run_state"]["state"] == "degraded"


@pytest.mark.filterwarnings("ignore:TensorQuill has recorded no steps")  # the other session's model never steps
def test_a_second_session_does_not_count_as_a_hook_that_gives_back():
    # Another session started after this one registers a global step pre-hook after this one's; it sets no
    # gradient, so the codebook run stays unnamed.
    torch.manual_seed(0)
    model = Quantizer()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None)
    other = tensorquill.init(nn.Linear(2, 2), sink=tensorquill.MemorySink(), heartbeat_seconds=None)
    torch.manual_seed(1)
    try:
        for _ in range(STEPS):
            model(torch.randn(8, 4)).pow(2).mean().backward()
            opt.step()
            opt.zero_grad()
            with torch.no_grad():
                z, index = model.last
                for code in index.unique():
                    model.codebook.weight[code].lerp_(z[index == code].mean(dim=0), 0.1)
    finally:
        other.close()
        session.close()
    _healthy_and_unnamed([r for r in sink.records if "step" in r])
