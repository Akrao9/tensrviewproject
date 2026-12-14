"""Every optimizer TensorQuill is run beside, held as it is recorded today (checklist item 1 of 0.1.0).

Each case trains the same seeded model three times, the batches drawn from the global generator:
without capture, with the usual capture, and with `updates=True`. The capture must change nothing
in training (the gradients each step and the final weights are bit for bit those of the run without
it), and what it records must be what the run did: the step numbers, each parameter's gradient norm,
each group's learning rate as the scheduler set it for that step, the weight norms on the steps the
weight check is scheduled for (`weights=2`: steps 1 and 3), and, with `updates=True`, the RMS of the
update Adam and AdamW applied with decoupled weight decay taken out. An optimizer whose update is not
read is named once, on the first record, with the reason the capture gives today. Four steps hold the
recording; a run of `update_window + 2` records holds what `update_spike` reads. AMSGrad runs with a
second beta of 0.5, so its running maximum leaves the second moment within the four steps and a read
of the wrong one shows.

These tests are the parity gate for a rework of update capture: they state today's values and texts,
so a change of either has to be a change of these tests.
"""
from __future__ import annotations

import math

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import evidence as ev

STEPS, EVERY, WEIGHTS = 4, 2, 2
WEIGHT_STEPS = [1, 3]
DECAY = 0.1
NOT_ADAM = (
    "{} is not Adam or AdamW: the update size is worked out from the two moments Adam keeps "
    "(exp_avg and exp_avg_sq), which this optimizer does not have"
)
KEEPS_MOMENTS = (
    "{} is not Adam or AdamW: it keeps exp_avg and exp_avg_sq, but its update is not known to be worked out from them "
    "by Adam's formula"
)
WITH_MOMENTS = {"NAdam", "RAdam", "SparseAdam"}


def not_read_reason(why: str) -> str:
    return (KEEPS_MOMENTS if why in WITH_MOMENTS else NOT_ADAM).format(why)
HISTORY = ev.UPDATE_WINDOW + 2
MUON = pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="this PyTorch has no torch.optim.Muon")


class Dense(nn.Module):
    """Two layers with biases, the shape most of the optimizers are run on."""

    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Linear(8, 16)
        self.head = nn.Linear(16, 4)

    def forward(self, batch):
        inputs, target = batch
        return (self.head(torch.tanh(self.body(inputs))) - target).pow(2).mean()

    @staticmethod
    def batch():
        return torch.randn(16, 8), torch.randn(16, 4)


class Matrices(Dense):
    """Two-dimensional weights only, as Muon takes."""

    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Linear(8, 16, bias=False)
        self.head = nn.Linear(16, 4, bias=False)


class SparseBag(nn.Module):
    """Two embeddings with sparse gradients, as SparseAdam takes."""

    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Embedding(32, 8, sparse=True)
        self.head = nn.Embedding(6, 8, sparse=True)

    def forward(self, tokens):
        return (self.body(tokens) + self.head(torch.arange(tokens.shape[1]))).pow(2).mean()

    @staticmethod
    def batch():
        return torch.randint(0, 32, (4, 6))


class SignDescent(torch.optim.Optimizer):
    """A minimal custom optimizer: each weight moves by its learning rate against its gradient's sign."""

    def __init__(self, params, lr: float = 1e-2) -> None:
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is not None:
                    param.add_(param.grad.sign(), alpha=-group["lr"])
        return None


def groups(model: nn.Module, lr: float = 1e-2) -> list[dict]:
    """Two groups at different rates: the body at lr, the head at a third of it."""
    return [{"params": list(model.body.parameters()), "lr": lr}, {"params": list(model.head.parameters()), "lr": lr / 3}]


def one(make):
    return lambda model: [make(groups(model))]


OPT = torch.optim
CASES = {
    "Adam": (Dense, one(lambda g: OPT.Adam(g)), "decoupled"),
    "AdamW": (Dense, one(lambda g: OPT.AdamW(g, weight_decay=DECAY)), "decoupled"),
    "AdamW foreach": (Dense, one(lambda g: OPT.AdamW(g, weight_decay=DECAY, foreach=True)), "decoupled"),
    "AdamW fused": (Dense, one(lambda g: OPT.AdamW(g, weight_decay=DECAY, fused=True)), "decoupled"),
    "AdamW amsgrad": (Dense, one(lambda g: OPT.AdamW(g, weight_decay=DECAY, amsgrad=True, betas=(0.9, 0.5))), "decoupled"),
    "SGD": (Dense, one(lambda g: OPT.SGD(g, momentum=0.9)), "SGD"),
    "Muon": (Matrices, one(lambda g: OPT.Muon(g)), "Muon"),
    "Adafactor": (Dense, one(lambda g: OPT.Adafactor(g)), "Adafactor"),
    "Adagrad": (Dense, one(lambda g: OPT.Adagrad(g)), "Adagrad"),
    "Adadelta": (Dense, one(lambda g: OPT.Adadelta(g)), "Adadelta"),
    "Adamax": (Dense, one(lambda g: OPT.Adamax(g)), "Adamax"),
    "ASGD": (Dense, one(lambda g: OPT.ASGD(g)), "ASGD"),
    "NAdam": (Dense, one(lambda g: OPT.NAdam(g)), "NAdam"),
    "RAdam": (Dense, one(lambda g: OPT.RAdam(g)), "RAdam"),
    "RMSprop": (Dense, one(lambda g: OPT.RMSprop(g)), "RMSprop"),
    "Rprop": (Dense, one(lambda g: OPT.Rprop(g)), "Rprop"),
    "SparseAdam": (SparseBag, one(lambda g: OPT.SparseAdam(g)), "SparseAdam"),
    "custom sign": (Dense, one(lambda g: SignDescent(g)), "SignDescent"),
    "two optimizers": (
        Dense,
        lambda model: [OPT.AdamW(model.head.parameters(), lr=1e-2, weight_decay=DECAY), OPT.SGD(model.body.parameters(), lr=1e-2)],
        "SGD",
    ),
    "two optimizers, SGD leads": (
        Dense,
        lambda model: [OPT.SGD(model.body.parameters(), lr=1e-2), OPT.AdamW(model.head.parameters(), lr=1e-2, weight_decay=DECAY)],
        "SGD",
    ),
}
PARAMS = [pytest.param(name, marks=MUON) if name == "Muon" else name for name in CASES]


def rms(tensor: torch.Tensor) -> float:
    return (torch.linalg.vector_norm(tensor.double()) / math.sqrt(tensor.numel())).item()


def grad_norm(param: torch.Tensor) -> float:
    grad = param.grad.coalesce().values() if param.grad.is_sparse else param.grad
    return torch.linalg.vector_norm(grad.double()).item()


def train(name: str, mode: str, steps: int = STEPS, schedule: bool = True) -> dict:
    """One seeded run of case `name`: `mode` is "off" (no capture), "usual" or "updates". Returns the
    records and, from the run itself, what each step did."""
    shape, make, _ = CASES[name]
    torch.manual_seed(0)
    model = shape()
    optimizers = make(model)
    lead = optimizers[0]
    scheduler = torch.optim.lr_scheduler.LambdaLR(lead, lambda at: 1 / (1 + at)) if schedule else None
    named = dict(model.named_parameters())
    decay_of = {id(p): (g["weight_decay"] if "AdamW" in type(o).__name__ else 0.0)
                for o in optimizers for g in o.param_groups for p in g["params"]}
    lr_of = {id(p): g for o in optimizers for g in o.param_groups for p in g["params"]}
    seen: dict[str, list] = {"grads": [], "grad_tensors": [], "lr": [], "applied": [], "weights": []}
    sink = tensorquill.MemorySink()
    session = None
    if mode != "off":
        session = tensorquill.init(model, run_id="compat", sink=sink, every=EVERY, weights=WEIGHTS,
                                   updates=mode == "updates")
    try:
        for _ in range(steps):
            batch = shape.batch()
            for optimizer in optimizers:
                optimizer.zero_grad()
            model(batch).backward()
            seen["grads"].append({n: grad_norm(p) for n, p in named.items()})
            seen["grad_tensors"].append({n: p.grad.detach().to_dense().clone() for n, p in named.items()})
            seen["lr"].append([float(g["lr"]) for g in lead.param_groups])
            before = {n: p.detach().clone() for n, p in named.items()}
            for optimizer in optimizers:
                optimizer.step()
            seen["applied"].append({
                n: rms(before[n].double() * (1 - float(lr_of[id(p)]["lr"]) * decay_of[id(p)]) - p.detach().double())
                for n, p in named.items()
            })
            seen["weights"].append({n: torch.linalg.vector_norm(p.detach().double()).item() for n, p in named.items()})
            if scheduler is not None:
                scheduler.step()
    finally:
        if session is not None:
            session.close()
    return {"records": sink.records, "seen": seen, "final": {n: p.detach().clone() for n, p in named.items()},
            "names": list(named), "lead": lead}


def read(name: str) -> bool:
    return CASES[name][2] == "decoupled"


def update_names(name: str, run: dict) -> list[str]:
    """The parameters whose update is read: every one for Adam and AdamW, the head's alone when AdamW
    shares the model with SGD, none otherwise. Where SGD steps first it leads, AdamW's read is merged
    into the step's record after the lead ended it, and the recorded rates are SGD's."""
    if read(name):
        return run["names"]
    if name.startswith("two optimizers"):
        return ["head.weight", "head.bias"]
    return []


@pytest.fixture(scope="module")
def runs():
    cache: dict[tuple[str, str], dict] = {}

    def get(name: str, mode: str) -> dict:
        if (name, mode) not in cache:
            cache[(name, mode)] = train(name, mode)
        return cache[(name, mode)]

    return get


@pytest.mark.parametrize("name", PARAMS)
def test_capture_changes_nothing_in_training(name, runs):
    off, usual, updates = runs(name, "off"), runs(name, "usual"), runs(name, "updates")
    for other in (usual, updates):
        for at in range(STEPS):
            for param, grad in off["seen"]["grad_tensors"][at].items():
                assert torch.equal(grad, other["seen"]["grad_tensors"][at][param]), (name, at, param)
        assert other["seen"]["lr"] == off["seen"]["lr"]
        for param, weight in off["final"].items():
            assert torch.equal(weight, other["final"][param]), (name, param)


@pytest.mark.parametrize("name", PARAMS)
@pytest.mark.parametrize("mode", ["usual", "updates"])
def test_the_records_are_what_the_run_did(name, mode, runs):
    run, off = runs(name, mode), runs(name, "off")
    records = run["records"]
    assert [r["step"] for r in records] == list(range(STEPS))
    for at, record in enumerate(records):
        assert list(record["grad_norms"]) == run["names"]
        assert record["grad_norms"] == pytest.approx(off["seen"]["grads"][at], rel=1e-6), (name, at)
        assert record["grad_norm"] == pytest.approx(math.sqrt(sum(v * v for v in off["seen"]["grads"][at].values())), rel=1e-6)
        assert record["lr"] == off["seen"]["lr"][at]
        if at in WEIGHT_STEPS:
            assert list(record["weight_norms"]) == run["names"]
            assert record["weight_norms"] == pytest.approx(off["seen"]["weights"][at], rel=1e-6), (name, at)
            assert record["optimizer_ownership"] == {"state": "known", "unheld": [], "unheld_count": 0}
        else:
            assert "weight_norms" not in record
    assert records[1]["weight_dtypes"] == {"float32": len(run["names"])}
    assert records[3]["weights_unchanged"] == []


@pytest.mark.parametrize("name", PARAMS)
def test_the_usual_capture_records_no_update_and_the_same_rest(name, runs):
    usual, updates = runs(name, "usual")["records"], runs(name, "updates")["records"]
    assert all("update_rms" not in r and "update_not_read" not in r for r in usual)
    keep = ("step", "grad_norm", "grad_norms", "lr", "weight_norms", "weights_unchanged", "weight_dtypes", "optimizer_ownership")
    assert [{k: r.get(k) for k in keep} for r in usual] == [{k: r.get(k) for k in keep} for r in updates]


@pytest.mark.parametrize("name", PARAMS)
def test_updates_are_read_for_adam_and_adamw_and_every_other_optimizer_is_named_with_its_reason(name, runs):
    run, off = runs(name, "updates"), runs(name, "off")
    records = run["records"]
    held = update_names(name, run)
    for at, record in enumerate(records):
        if held:
            assert list(record["update_rms"]) == held
            for param in held:
                assert record["update_rms"][param] == pytest.approx(off["seen"]["applied"][at][param], rel=2e-4), (name, at, param)
        else:
            assert "update_rms" not in record
    why = CASES[name][2]
    if read(name):
        assert all("update_not_read" not in r for r in records)
        return
    said = not_read_reason(why)
    assert records[0]["update_not_read"] == {why: said}
    assert all("update_not_read" not in r for r in records[1:])
    found = next(n for n in tensorquill.build_evidence(records)["not_checked"] if n["check"] == "update_size")
    assert found == {"check": "update_size", "kinds": ["update_spike"], "optimizers": [why], "reason": f"{why}: {said}", "step": 0}


@pytest.mark.parametrize("name", PARAMS)
def test_with_enough_history_the_update_rule_is_judged_or_says_why_not(name):
    records = train(name, "updates", steps=HISTORY, schedule=False)["records"]
    assert [r["step"] for r in records] == list(range(HISTORY))
    evidence = tensorquill.build_evidence(records)
    check = evidence["kind_checks"]["update_spike"]
    assert [i for i in evidence["incidents"] if i["kind"] == "update_spike"] == []
    entry = next((n for n in evidence.get("not_checked", []) if n["check"] == "update_size"), None)
    if read(name):
        assert (check["value"], check["records"], check["records_needed"], check["enough_history"]) == ("checked", HISTORY, HISTORY, True)
        assert entry is None
        return
    why = CASES[name][2]
    reason = f"{why}: {not_read_reason(why)}"
    expected = HISTORY if name.startswith("two optimizers") else 0
    assert (check["value"], check["records"], check["reason"]) == ("unavailable", expected, reason)
    assert entry["reason"] == reason and evidence["run_state"]["state"] == "degraded"
