"""Each optimizer's parameters have their gradient norms read at that optimizer's own step.

Before, gradients were read once a step, at the step of the optimizer that ends it (the lead, the first that
ever stepped, `ends_step=`, or the scaler's update). A parameter only another optimizer steps, on a gradient made
after that read and cleared before the next (a GAN's generator stepped after its critic), had no gradient norm
and was named under `grads_not_read`; one whose gradient at the read was not the one its optimizer stepped on (a
critic read at the generator's step under `ends_step=`, a head trained by a second loss in Lightning's manual
optimization) was recorded with the wrong norm. Now the global optimizer step hooks read, at each optimizer's step,
the parameters that optimizer holds, on the device, into the same step's record; the step still ends once, where
it did. A parameter no optimizer seen stepping holds is read at the step's end, as before. An optimizer that steps
several times in one step (`n_critic` critic steps before the generator ends the step) leaves its last read, as a
second `record_grads()` in one step does. A parameter two optimizers hold keeps the later read that found a
gradient.

With `auto_step=False` the session learns which parameters an optimizer holds from the same global hooks, which
fire whoever calls `optimizer.step()`, or from `init(optimizers=...)` for a stepper whose step fires none: an EMA
target no known optimizer holds is then not named, as with automatic steps; with neither, whether an optimizer
holds it stays not known. With several optimizers the drift check's observation of a step is completed after each
later optimizer's step, for that optimizer's parameters, into the same record.

All on the CPU (an Apple M1 Pro, Dec 5, 2026). No GPU, no real DDP.
"""

from __future__ import annotations

import warnings
from datetime import timedelta

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import distributed as D
from tensorquill.evidence import build_evidence

STEPS = 16  # weight checks at steps 3, 7, 11 and 15 with weights=4


def _norms(module: nn.Module, prefix: str) -> dict[str, float]:
    return {f"{prefix}.{name}": float(torch.linalg.vector_norm(p.grad)) for name, p in module.named_parameters()
            if p.grad is not None}


def _records(sink: tensorquill.MemorySink) -> list[dict]:
    return [r for r in sink.records if "step" in r]


def _said(records: list[dict]) -> dict[str, str]:
    return {name: why for r in records for name, why in (r.get("grads_not_read") or {}).items()}


def _healthy(records: list[dict]) -> None:
    assert _said(records) == {}
    evidence = build_evidence(records)
    assert evidence["kind_checks"]["grad_spike"]["value"] == "checked"
    assert evidence["run_state"]["state"] == "healthy"


def _read_as(record: dict, want: dict[str, float]) -> None:
    got = {name: record["grad_norms"].get(name) for name in want}
    assert got == pytest.approx(want, rel=1e-6), record["step"]


class Gan(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.generator = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 4))
        self.critic = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))


GENERATOR = ["generator.0.bias", "generator.0.weight", "generator.2.bias", "generator.2.weight"]
CRITIC = ["critic.0.bias", "critic.0.weight", "critic.2.bias", "critic.2.weight"]


def _gan(n_critic: int, iterations: int, *, ends_step: bool = False, compiled: bool = False, **init_kwargs):
    """A GAN loop: n_critic critic steps, then one generator step whose backward also leaves gradients on the
    critic, cleared after it. Returns the records and, for each optimizer step, which optimizer stepped and the
    norms of the gradients it stepped on."""
    torch.manual_seed(0)
    model = Gan()
    o_critic = torch.optim.Adam(model.critic.parameters(), lr=1e-3)
    o_generator = torch.optim.Adam(model.generator.parameters(), lr=1e-3)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None,
                               **({"ends_step": o_generator} if ends_step else {}), **init_kwargs)
    generator, critic = model.generator, model.critic
    if compiled:
        # The generator only: each of its calls takes an input of one shape that needs no gradient. (The critic is
        # called on inputs that need a gradient and on ones that do not, which Dynamo compiles twice with or without
        # TensorQuill.)
        generator = torch.compile(model.generator, backend="aot_eager")
    stepped: list[tuple[str, dict[str, float]]] = []
    torch.manual_seed(1)
    for _ in range(iterations):
        for _ in range(n_critic):
            fake = generator(torch.randn(8, 2)).detach()
            (critic(fake).mean() - critic(torch.randn(8, 4)).mean()).backward()
            stepped.append(("critic", _norms(model.critic, "critic")))
            o_critic.step()
            o_critic.zero_grad()
        (-critic(generator(torch.randn(8, 2))).mean()).backward()
        stepped.append(("generator", _norms(model.generator, "generator")))
        o_generator.step()
        o_generator.zero_grad()
        o_critic.zero_grad()
    session.close()
    return _records(sink), stepped


@pytest.mark.parametrize(("n_critic", "pinned"), [(1, False), (5, False), (1, True)])
def test_a_gan_generator_is_read_at_its_own_step(n_critic, pinned, monkeypatch):
    # The critic leads: each critic step ends a step. The generator steps after it and its read is written on
    # the step it follows, the iteration's last critic step; the critic's own norms are its step's. With every=4
    # the step a full ring keeps back takes the generator's read after it was flushed, on the blocking path and
    # on the pinned one (its copier stood in on the CPU, as test_pinned_flush does).
    if pinned:
        from test_pinned_flush import FakeCopies

        from tensorquill import capture

        copies = FakeCopies("late")
        monkeypatch.setattr(capture, "_pinned_backend", lambda device: copies)
    records, stepped = _gan(n_critic, 4 if n_critic > 1 else STEPS, **({"pinned_flush": True} if pinned else {}))
    critic_steps = [norms for who, norms in stepped if who == "critic"]
    assert len(records) == len(critic_steps)
    generator_reads = iter(norms for who, norms in stepped if who == "generator")
    for i, (record, critic) in enumerate(zip(records, critic_steps)):
        _read_as(record, critic)
        if i % n_critic == n_critic - 1:
            _read_as(record, next(generator_reads))
        else:
            assert not set(GENERATOR) & set(record["grad_norms"]), record["step"]
    _healthy(records)


@pytest.mark.parametrize("n_critic", [1, 5])
def test_with_the_generator_ending_the_step_the_critic_keeps_its_last_read(n_critic):
    # ends_step=generator: one step an iteration. The critic steps n_critic times in it, and its norms are those
    # of its last step, not the gradients the generator's loss left on it at the generator's step.
    records, stepped = _gan(n_critic, 4 if n_critic > 1 else STEPS, ends_step=True)
    assert len(records) == len(stepped) // (n_critic + 1)
    for i, record in enumerate(records):
        block = stepped[i * (n_critic + 1):(i + 1) * (n_critic + 1)]
        _read_as(record, block[n_critic - 1][1])  # the critic's last step
        _read_as(record, block[n_critic][1])  # the generator's
    _healthy(records)


def test_a_compiled_gan_is_read_at_each_step_with_no_recompile():
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    with torch._dynamo.config.patch(error_on_recompile=True):
        records, stepped = _gan(1, 8, compiled=True)
    assert dict(torch._dynamo.utils.counters["graph_break"]) == {}
    assert torch._dynamo.utils.counters["frames"]["ok"] >= 1
    for record, (critic, generator) in zip(records, zip(stepped[::2], stepped[1::2])):
        assert {k: v for k, v in record["grad_norms"].items() if k in GENERATOR} == pytest.approx(generator[1], rel=1e-5)
        assert {k: v for k, v in record["grad_norms"].items() if k in CRITIC} == pytest.approx(critic[1], rel=1e-5)
    _healthy(records)


class Three(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a, self.b, self.c = nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 4)


def test_three_optimizers_each_read_at_its_step():
    torch.manual_seed(0)
    model = Three()
    parts = [("a", model.a), ("b", model.b), ("c", model.c)]
    optimizers = [torch.optim.SGD(part.parameters(), lr=1e-2) for _, part in parts]
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None)
    torch.manual_seed(1)
    wanted = []
    for _ in range(STEPS):
        step: dict[str, float] = {}
        for (name, part), opt in zip(parts, optimizers):
            part(torch.randn(8, 4)).pow(2).mean().backward()
            step.update(_norms(part, name))
            opt.step()
            opt.zero_grad()
        wanted.append(step)
    session.close()
    records = _records(sink)
    assert len(records) == STEPS
    for record, want in zip(records, wanted):
        assert set(record["grad_norms"]) == set(want)
        _read_as(record, want)
    _healthy(records)


def test_a_layer_two_optimizers_hold_keeps_the_later_read():
    # first holds a and b, second b and c. One iteration: a loss through a and b, first steps; a loss through b
    # and c adds to b's gradient, second steps on it; then both clear. b keeps second's read, the gradient second
    # stepped on; c, which had no gradient at first's step, is read at second's.
    torch.manual_seed(0)
    model = Three()
    first = torch.optim.SGD([*model.a.parameters(), *model.b.parameters()], lr=1e-2)
    second = torch.optim.SGD([*model.b.parameters(), *model.c.parameters()], lr=1e-2)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None)
    torch.manual_seed(1)
    wanted = []
    for _ in range(STEPS):
        model.b(model.a(torch.randn(8, 4))).pow(2).mean().backward()
        step = _norms(model.a, "a")
        first.step()
        model.c(model.b(torch.randn(8, 4))).pow(2).mean().backward()
        step.update({**_norms(model.b, "b"), **_norms(model.c, "c")})
        second.step()
        first.zero_grad()
        second.zero_grad()
        wanted.append(step)
    session.close()
    records = _records(sink)
    assert len(records) == STEPS
    for record, want in zip(records, wanted):
        _read_as(record, want)
    _healthy(records)


def test_amp_with_two_optimizers_reads_each_at_its_step():
    # A GradScaler on CPU autocast steps both optimizers; scaler.update() ends the step. Each optimizer's
    # gradients are read at its step, after scaler.step unscaled them.
    torch.manual_seed(0)
    model = Gan()
    o_critic = torch.optim.SGD(model.critic.parameters(), lr=1e-3)
    o_generator = torch.optim.SGD(model.generator.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", init_scale=2.0**8)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None,
                               scaler=scaler)
    torch.manual_seed(1)
    wanted = []
    for _ in range(STEPS):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            fake = model.generator(torch.randn(8, 2)).detach()
            loss = model.critic(fake).float().mean() - model.critic(torch.randn(8, 4)).float().mean()
        scaler.scale(loss).backward()
        scaler.unscale_(o_critic)
        step = _norms(model.critic, "critic")
        scaler.step(o_critic)
        o_critic.zero_grad()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = -model.critic(model.generator(torch.randn(8, 2))).float().mean()
        scaler.scale(loss).backward()
        scaler.unscale_(o_generator)
        step.update(_norms(model.generator, "generator"))
        scaler.step(o_generator)
        o_generator.zero_grad()
        o_critic.zero_grad()
        scaler.update()
        wanted.append(step)
    session.close()
    records = _records(sink)
    assert len(records) == STEPS
    for record, want in zip(records, wanted):
        assert set(record["grad_norms"]) == set(want)
        _read_as(record, want)
    _healthy(records)


def test_an_optimizer_the_scaler_skips_is_read_at_the_update():
    # Two optimizers through one GradScaler; at step 5 the second's gradient holds an Inf, so the scaler skips that
    # optimizer (its hooks never run) and steps the first. The second's parameters are read at scaler.update(), the
    # step's end, so the Inf that made the scaler skip it is in the record, beside the scaler's verdict.
    torch.manual_seed(0)
    model = Three()
    first = torch.optim.SGD(model.a.parameters(), lr=1e-2)
    second = torch.optim.SGD(model.b.parameters(), lr=1e-2)
    scaler = torch.amp.GradScaler("cpu", init_scale=2.0**4)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None,
                               scaler=scaler)
    torch.manual_seed(1)
    for step in range(8):
        first.zero_grad()
        second.zero_grad()
        scaler.scale(model.b(model.a(torch.randn(8, 4))).pow(2).mean()).backward()
        if step == 5:
            model.b.weight.grad.view(-1)[0] = float("inf")
        scaler.step(first)
        scaler.step(second)
        scaler.update()
    session.close()
    records = _records(sink)
    assert records[5]["grad_norms"]["b.weight"] == float("inf")
    assert all(set(r["grad_norms"]) == {"a.weight", "a.bias", "b.weight", "b.bias"} for r in records)
    assert records[5]["step_skipped"] is True


@pytest.mark.parametrize("every", [50, 1])
def test_lightning_manual_optimization_reads_each_optimizer_at_its_step(tmp_path, monkeypatch, every):
    L = pytest.importorskip("lightning.pytorch")
    from tensorquill.integrations.lightning import TensorQuillCallback

    class TwoLosses(L.LightningModule):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.body = nn.Linear(4, 8)
            self.head = nn.Linear(8, 1)
            self.automatic_optimization = False
            self.wanted = []

        def training_step(self, batch, batch_idx):
            first, second = self.optimizers()
            loss = self.head(torch.tanh(self.body(batch))).pow(2).mean()  # trains the body; leaves the head a gradient
            first.zero_grad()
            self.manual_backward(loss)
            step = _norms(self.body, "body")
            first.step()
            other = (self.head(torch.tanh(self.body(batch)).detach()) - 1).pow(2).mean()  # the head's own loss
            second.zero_grad()
            self.manual_backward(other)
            step.update(_norms(self.head, "head"))
            second.step()
            self.wanted.append(step)

        def configure_optimizers(self):
            return (torch.optim.AdamW(self.body.parameters(), lr=1e-2),
                    torch.optim.AdamW(self.head.parameters(), lr=1e-2))

        def train_dataloader(self):
            torch.manual_seed(0)
            return torch.utils.data.DataLoader(torch.randn(32, 4), batch_size=8)

    monkeypatch.chdir(tmp_path)
    sink = tensorquill.MemorySink()
    module = TwoLosses()
    trainer = L.Trainer(
        default_root_dir=tmp_path, max_epochs=1, callbacks=[TensorQuillCallback(sink=sink, every=every)],
        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False, logger=False,
        accelerator="cpu", devices=1,
    )
    trainer.fit(module)
    records = _records(sink)
    assert [r["step"] for r in records] == [0, 1, 2, 3]
    for record, want in zip(records, module.wanted):
        # The head's norm is that of the gradient the second optimizer stepped on, not the first loss's.
        _read_as(record, want)


# ---- auto_step=False: which parameters an optimizer holds --------------------------------------------


class Online(nn.Module):
    """An online network and an EMA target of it with requires_grad left on (BYOL, MoCo)."""

    def __init__(self) -> None:
        super().__init__()
        self.online = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
        self.target = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.online(x)


class HandSGD:
    """A stepper that is not a torch.optim.Optimizer: its step fires no optimizer hook."""

    def __init__(self, params, lr: float = 1e-2) -> None:  # noqa: ANN001
        self.param_groups = [{"params": list(params), "lr": lr}]

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.add_(p.grad, alpha=-group["lr"])

    def zero_grad(self) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                p.grad = None


TARGET = ["target.0.bias", "target.0.weight", "target.2.bias", "target.2.weight"]


def _ema_run(make_opt, **init_kwargs) -> list[dict]:  # noqa: ANN001
    torch.manual_seed(0)
    model = Online()
    opt = make_opt(model.online.parameters())
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, auto_step=False,
                               heartbeat_seconds=None, **({"optimizers": [opt]} if init_kwargs.pop("given", False) else {}),
                               **init_kwargs)
    torch.manual_seed(1)
    for _ in range(STEPS):
        model(torch.randn(8, 4)).pow(2).mean().backward()
        opt.step()
        session.step()
        opt.zero_grad()
        with torch.no_grad():
            for t, o in zip(model.target.parameters(), model.online.parameters()):
                t.lerp_(o, 0.01)
    session.close()
    return _records(sink)


def test_an_ema_target_with_manual_steps_is_not_named_when_the_hooks_see_the_optimizer():
    records = _ema_run(lambda params: torch.optim.SGD(params, lr=1e-2))
    _healthy(records)
    assert records[-1]["optimizer_ownership"]["state"] == "known"
    assert sorted(records[-1]["optimizer_ownership"]["unheld"]) == TARGET


def test_an_ema_target_with_manual_steps_is_not_named_when_its_stepper_is_given():
    records = _ema_run(HandSGD, given=True)
    _healthy(records)
    assert sorted(records[-1]["optimizer_ownership"]["unheld"]) == TARGET


def test_an_ema_target_with_neither_stays_not_known():
    records = _ema_run(HandSGD)
    said = _said(records)
    assert sorted(said) == TARGET
    assert all("whether an optimizer holds it is not known" in why for why in said.values())
    assert records[-1]["optimizer_ownership"]["state"] == "unknown"
    evidence = build_evidence(records)
    assert evidence["kind_checks"]["grad_spike"]["value"] == "unavailable"
    assert evidence["run_state"]["state"] == "degraded"


def test_the_manual_hooks_count_no_step_and_read_nothing():
    # With auto_step=False the hooks only learn what an optimizer holds: optimizer.step() ends no step and
    # reads no gradient; session.step() does both.
    torch.manual_seed(0)
    model = Online()
    opt = torch.optim.SGD(model.online.parameters(), lr=1e-2)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1, auto_step=False, heartbeat_seconds=None)
    for _ in range(3):
        model(torch.randn(8, 4)).pow(2).mean().backward()
        opt.step()
        opt.zero_grad()  # before session.step(): nothing left to read
        session.step()
    session.close()
    records = _records(sink)
    assert [r["step"] for r in records] == [0, 1, 2]
    assert all(r["grad_norms"] == {} for r in records)


@pytest.mark.parametrize("bad", ["not a list", [object()], [torch.nn.Linear(2, 2)]])
def test_optimizers_that_are_not_optimizers_are_refused_at_init(bad):
    with pytest.raises((TypeError, ValueError)):
        tensorquill.init(Online(), sink=tensorquill.MemorySink(), auto_step=False, heartbeat_seconds=None,
                         optimizers=bad)


def test_optimizers_is_refused_with_automatic_steps():
    model = Online()
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    with pytest.raises(ValueError, match="auto_step=False"):
        tensorquill.init(model, sink=tensorquill.MemorySink(), heartbeat_seconds=None, optimizers=[opt])


def test_manual_hooks_under_warnings_as_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        records = _ema_run(lambda params: torch.optim.SGD(params, lr=1e-2), quiet=True)
    _healthy(records)


# ---- the drift check with several optimizers ------------------------------------------------------


@pytest.fixture
def world1(tmp_path):
    dist = torch.distributed
    if not dist.is_available():
        pytest.skip("needs torch.distributed")
    if dist.is_initialized():
        pytest.skip("a process group is already initialized in this process")
    dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "store1"), 1), rank=0, world_size=1,
                            timeout=timedelta(seconds=15))
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(("every", "replica_every", "pinned"), [(1, 1, False), (2, 2, False), (4, 2, False),
                                                                (3, 5, False), (2, 2, True), (4, 4, True)])
def test_the_drift_observation_holds_the_second_optimizers_step(world1, every, replica_every, pinned, monkeypatch):
    # The observation is made when the lead's step ends; the second optimizer's parameters are observed again
    # after its step, into the same record, so every parameter is as the whole iteration left it.
    torch.manual_seed(0)
    model = Three()
    first = torch.optim.SGD([*model.a.parameters()], lr=0.1)
    second = torch.optim.SGD([*model.b.parameters(), *model.c.parameters()], lr=0.1)
    sink = tensorquill.MemorySink()
    if pinned:
        from test_pinned_flush import FakeCopies

        from tensorquill import capture

        copies = FakeCopies("late")
        monkeypatch.setattr(capture, "_pinned_backend", lambda device: copies)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, run_id="g2", sink=sink, replica_group=world1, heartbeat_seconds=None,
                                   stack_seconds=None, every=every, replica_every=replica_every, pinned_flush=pinned)
    assert session.pinned_flush is pinned
    after: list[dict[str, tuple[float, float]]] = []
    torch.manual_seed(1)
    for _ in range(11):
        model.c(model.b(model.a(torch.randn(8, 4)))).pow(2).mean().backward()
        first.step()
        second.step()
        first.zero_grad()
        second.zero_grad()
        after.append({name: (float(torch.linalg.vector_norm(p.detach(), dtype=torch.float64)),
                             float(p.detach().sum(dtype=torch.float64))) for name, p in model.named_parameters()})
    session.close()
    observed = {r["step"]: r["replica"] for r in sink.records if "replica" in r}
    assert sorted(observed) == [s for s in range(11) if (s + 1) % replica_every == 0]
    for step, obs in observed.items():
        assert obs["unread"] == {}
        assert list(obs["params"]) == ["a.weight", "a.bias", "b.weight", "b.bias", "c.weight", "c.bias"]
        for name, entry in obs["params"].items():
            assert entry["fp"][0] == pytest.approx(after[step][name][0], rel=1e-12), (step, name)
            assert entry["fp"][1] == pytest.approx(after[step][name][1], rel=1e-12, abs=1e-12), (step, name)
            p = dict(model.named_parameters())[name]
            assert entry["shape"] == list(p.shape)
    # The signatures are those of the weights as the iteration left them: the last step's equal a fresh reading.
    last = max(observed)
    if last == 10:
        for name, p in model.named_parameters():
            total = D.fold64_sum(p.detach())
            want = D.fold64_finish(int(total), "float32", list(p.shape))
            assert observed[last]["params"][name]["sig"] == str(want), name


def test_a_read_by_hand_before_clipping_is_kept_when_a_later_optimizer_steps():
    # session.record_grads() by hand, before clipping, records the unclipped norms (its documented use). A later
    # optimizer's own read, after the clip, fills only what that read did not find: every norm stays unclipped.
    torch.manual_seed(0)
    model = Three()
    first = torch.optim.SGD(model.a.parameters(), lr=1e-2)
    second = torch.optim.SGD([*model.b.parameters(), *model.c.parameters()], lr=1e-2)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None)
    torch.manual_seed(1)
    wanted = []
    for _ in range(STEPS):
        model.c(model.b(model.a(torch.randn(8, 4)))).pow(2).mean().backward()
        wanted.append({**_norms(model.a, "a"), **_norms(model.b, "b"), **_norms(model.c, "c")})
        session.record_grads()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1e-3)
        first.step()
        second.step()
        first.zero_grad()
        second.zero_grad()
    session.close()
    records = _records(sink)
    for record, want in zip(records, wanted):
        _read_as(record, want)


def test_a_gan_under_warnings_as_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        records, stepped = _gan(1, STEPS, quiet=True)
    generator = [norms for who, norms in stepped if who == "generator"]
    for record, want in zip(records, generator):
        _read_as(record, want)
    _healthy(records)



# ---- Round 2 (Dec 5, 2026): an independent review of 175e54e2 ------------------------------------------------------


def _count_device_tensors(monkeypatch):
    made: list[object] = []
    real = torch.tensor

    def counting(*args, **kwargs):  # noqa: ANN002, ANN003
        if kwargs.get("device") is not None:
            made.append(kwargs["device"])
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", counting)
    return made, real


@pytest.mark.parametrize("count", [33, 200])
@pytest.mark.parametrize("in_backward", [True, False])
@pytest.mark.parametrize("held", [1, 2])
def test_an_optimizer_per_parameter_makes_no_device_index_after_warm_up(count, in_backward, held, monkeypatch):
    # The review's file holds 48; here 33 (one past the session's 32 kept index sets) and 200, each optimizer holding
    # one parameter, or a layer's weight and bias (held=2: `count` layers). On CUDA a device index made from host
    # integers is a blocking copy, a sync per optimizer per step.
    torch.manual_seed(0)
    model = nn.Sequential(*[nn.Linear(4, 4, bias=held == 2) for _ in range(count)])
    params = list(model.parameters())
    if held == 2:
        layers = {p: layer for layer in model for p in layer.parameters()}
        by_layer = {layer: torch.optim.SGD(layer.parameters(), lr=1e-3) for layer in model}
        optimizers = {p: by_layer[layers[p]] for p in params}
    else:
        optimizers = {p: torch.optim.SGD([p], lr=1e-3) for p in params}
    names = {id(p): name for name, p in model.named_parameters()}
    stepped: dict[str, float] = {}

    def step(p: torch.Tensor) -> None:
        opt = optimizers[p]
        if any(q.grad is None for group in opt.param_groups for q in group["params"]):
            return  # a layer's optimizer steps once both its weight and bias have their gradient
        for group in opt.param_groups:
            for q in group["params"]:
                stepped[names[id(q)]] = float(torch.linalg.vector_norm(q.grad))
        opt.step()
        opt.zero_grad()

    if in_backward:
        for p in params:
            p.register_post_accumulate_grad_hook(step)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=8, heartbeat_seconds=None)
    wanted, made, real = [], None, torch.tensor
    torch.manual_seed(1)
    for i in range(12):
        if i == 6:
            made, real = _count_device_tensors(monkeypatch)
        stepped.clear()
        model(torch.randn(2, 4)).pow(2).mean().backward()
        if not in_backward:
            for p in params:
                step(p)
        wanted.append(dict(stepped))
    monkeypatch.setattr(torch, "tensor", real)
    session.close()
    assert made == []
    records = _records(sink)
    for record, want in zip(records, wanted):
        assert record["grad_norms"] == pytest.approx(want, rel=1e-6)


def test_an_optimizer_step_in_a_compiled_function_adds_no_frame_under_manual_steps():
    # auto_step=False: the hook that learns what an optimizer holds returns at once while Dynamo traces, so a
    # compiled function that calls opt.step() compiles as many frames as with no session at all. Each side runs in a
    # process of its own (review of 4eb5d432): in one process the second side's compile of opt.step reuses what the
    # first compiled, and the count held with the fix turned off.
    # On Python 3.14 (PyTorch 2.15) the frame counts differ whatever the hook does: with any global step pre-hook
    # registered, Dynamo cannot resume from the graph break inside the optimizer's step wrapper, does not convert the
    # wrapper and runs it eagerly, and counts the frames it then looks at once (75 against 62 with no session, and 75
    # with the hook's early return taken out; the graphs compiled are 2 on each side; measured on an Apple M1 Pro,
    # CPython 3.14.10, Dec 5, 2026). There the test holds only that the session adds no compiled graph.
    # Python 3.13 does the same (80 frames against 60, 2 graphs on each side, and the same 80 and 60 for 3, 30 and 300
    # steps, so it is counted once and not at each step; CPython 3.13.9, PyTorch 2.15.0, Apple M1 Pro, Dec 7, 2026).
    # The nightly cell for 3.13 failed on this from the night the test was written; 3.10 to 3.12 count the same frames.
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    script = (
        "import json, sys, warnings, torch\n"
        "from torch import nn\n"
        "import tensorquill\n"
        "warnings.simplefilter('ignore')\n"
        "torch.manual_seed(0)\n"
        "model = nn.Linear(4, 4)\n"
        "opt = torch.optim.SGD(model.parameters(), lr=1e-2)\n"
        "session = (tensorquill.init(model, sink=tensorquill.MemorySink(), auto_step=False, heartbeat_seconds=None)\n"
        "           if sys.argv[1] == 'session' else None)\n"
        "@torch.compile(backend='aot_eager')\n"
        "def train_step(x):\n"
        "    model(x).pow(2).mean().backward()\n"
        "    opt.step()\n"
        "    opt.zero_grad()\n"
        "for _ in range(3):\n"
        "    train_step(torch.randn(8, 4))\n"
        "    if session is not None:\n"
        "        session.step()\n"
        "if session is not None:\n"
        "    session.close()\n"
        "counters = torch._dynamo.utils.counters\n"
        "print(json.dumps([int(counters['frames']['total']), int(counters['stats']['unique_graphs'])]))\n"
    )
    src = str(Path(tensorquill.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}

    def run(side: str) -> list:
        done = subprocess.run([sys.executable, "-c", script, side], capture_output=True, text=True, env=env,
                              timeout=300)
        assert done.returncode == 0, done.stderr[-2000:]
        return json.loads(done.stdout.strip().splitlines()[-1])

    with_session, without = run("session"), run("none")
    assert with_session[1] == without[1]
    if sys.version_info < (3, 13):
        assert with_session[0] == without[0]

def test_a_second_optimizer_the_scaler_skips_twice_is_read_unscaled():
    # No explicit unscale_: scaler.step unscales each optimizer's gradients just before its step. The second
    # optimizer's first weight gets an Inf at steps 5 and 6, so the scaler skips that optimizer twice in a row; its
    # second weight's finite gradient is recorded as scaler.step left it, unscaled, on both steps (before, at the
    # second skip it was read at the first optimizer's step, still scaled).
    torch.manual_seed(0)
    model = Three()
    first = torch.optim.SGD(model.a.parameters(), lr=1e-2)
    second = torch.optim.SGD([model.b.weight, model.c.weight], lr=1e-2)
    scaler = torch.amp.GradScaler("cpu", init_scale=2.0**8)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None,
                               scaler=scaler)
    torch.manual_seed(1)
    wanted = []
    for step in range(10):
        first.zero_grad()
        second.zero_grad()
        scaler.scale(model.c(model.b(model.a(torch.randn(8, 4)))).pow(2).mean()).backward()
        if step in (5, 6):
            model.b.weight.grad.view(-1)[0] = float("inf")
        scaler.step(first)
        scaler.step(second)
        wanted.append(float(torch.linalg.vector_norm(model.c.weight.grad)))
        scaler.update()
    session.close()
    records = _records(sink)
    assert [r["grad_norms"]["c.weight"] for r in records] == pytest.approx(wanted, rel=1e-6)


def test_a_later_optimizer_observed_again_makes_no_device_index_after_warm_up(world1, monkeypatch):
    torch.manual_seed(0)
    model = Three()
    first = torch.optim.SGD([*model.a.parameters()], lr=0.1)
    second = torch.optim.SGD([*model.b.parameters(), *model.c.parameters()], lr=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, run_id="g2r", sink=tensorquill.MemorySink(), replica_group=world1,
                                   heartbeat_seconds=None, stack_seconds=None, every=2, replica_every=1)
    made, real = None, torch.tensor
    for i in range(8):
        if i == 4:
            made, real = _count_device_tensors(monkeypatch)
        model.c(model.b(model.a(torch.randn(8, 4)))).pow(2).mean().backward()
        first.step()
        second.step()
        first.zero_grad()
        second.zero_grad()
    monkeypatch.setattr(torch, "tensor", real)
    session.close()
    assert made == []




# ---- Branches the review of 4eb5d432 found held by no test (Dec 5, 2026) ----------------------------------------------


class Layers(nn.Module):
    """Four layers in a chain; `skip` leaves `c` out of the forward (its parameters get no gradient)."""

    def __init__(self, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.a, self.b, self.c, self.d = (nn.Linear(4, 4).to(dtype) for _ in range(4))
        self.skip = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.b(self.a(x))
        if not self.skip:
            x = self.c(x)
        return self.d(x)


def test_a_read_by_hand_stays_against_one_parameter_optimizers():
    # The lead holds a; each of b's and c's four parameters has an optimizer of its own, stepping after the lead on the
    # same backward. session.record_grads() by hand before clipping: every norm stays the unclipped one, the single-
    # parameter optimizers' too (their straight read is not taken when the step was read by hand, and the one-row merge
    # only fills a row that has no read).
    torch.manual_seed(0)
    model = Layers()
    lead = torch.optim.SGD([*model.a.parameters(), *model.d.parameters()], lr=1e-2)
    singles = [torch.optim.SGD([p], lr=1e-2) for p in [*model.b.parameters(), *model.c.parameters()]]
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None)
    torch.manual_seed(1)
    wanted = []
    for _ in range(STEPS):
        model(torch.randn(8, 4)).pow(2).mean().backward()
        wanted.append({**_norms(model.a, "a"), **_norms(model.b, "b"), **_norms(model.c, "c"), **_norms(model.d, "d")})
        session.record_grads()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1e-3)
        lead.step()
        for opt in singles:
            opt.step()
        lead.zero_grad()
        for opt in singles:
            opt.zero_grad()
    session.close()
    for record, want in zip(_records(sink), wanted):
        _read_as(record, want)


@pytest.mark.parametrize("held", [1, 2])
def test_a_parameter_with_no_gradient_does_not_get_the_step_befores_norm(held):
    # float64 weights, which the straight one-parameter read does not take, so every later optimizer's read goes
    # through the scratch merge; c's optimizer (held=1: one per parameter; held=2: one for c's weight and bias) steps
    # every iteration, and c is left out of the forward on odd steps: those records have no norm for c, not the one
    # the step before read.
    torch.manual_seed(0)
    model = Layers(torch.float64)
    lead = torch.optim.SGD([*model.a.parameters(), *model.b.parameters(), *model.d.parameters()], lr=1e-2)
    later = ([torch.optim.SGD([p], lr=1e-2) for p in model.c.parameters()] if held == 1
             else [torch.optim.SGD(model.c.parameters(), lr=1e-2)])
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None)
    torch.manual_seed(1)
    for step in range(STEPS):
        model.skip = step % 2 == 1
        model(torch.randn(8, 4, dtype=torch.float64)).pow(2).mean().backward()
        lead.step()
        for opt in later:
            opt.step()
        lead.zero_grad()
        for opt in later:
            opt.zero_grad()
    session.close()
    for record in _records(sink):
        has = {"c.weight", "c.bias"} & set(record["grad_norms"])
        assert has == (set() if record["step"] % 2 else {"c.weight", "c.bias"}), record["step"]


def test_a_later_optimizer_with_a_parameter_left_without_a_gradient_keeps_its_other_norms():
    # One later optimizer holds c's weight and d's weight; c is left out of the forward on odd steps, so there the
    # optimizer's read finds one gradient of its two: d's weight is still read (the optimizer's whole index is used
    # only when every one of its parameters had a gradient).
    torch.manual_seed(0)
    model = Layers()
    lead = torch.optim.SGD([*model.a.parameters(), *model.b.parameters(), model.c.bias, model.d.bias], lr=1e-2)
    later = torch.optim.SGD([model.c.weight, model.d.weight], lr=1e-2)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, weights=4, heartbeat_seconds=None)
    torch.manual_seed(1)
    wanted = []
    for step in range(STEPS):
        model.skip = step % 2 == 1
        model(torch.randn(8, 4)).pow(2).mean().backward()
        wanted.append(float(torch.linalg.vector_norm(model.d.weight.grad)))
        lead.step()
        later.step()
        lead.zero_grad()
        later.zero_grad()
    session.close()
    records = _records(sink)
    assert [r["grad_norms"].get("d.weight") for r in records] == pytest.approx(wanted, rel=1e-6)
    assert all(("c.weight" in r["grad_norms"]) == (r["step"] % 2 == 0) for r in records)
