"""PyTorch steps an optimizer in two places only to initialise its state; neither call is a training step.

Before it reads or loads an optimizer's state, `torch.distributed.checkpoint.state_dict` calls
`_init_optim_state`: when the optimizer holds no state and no parameter has a gradient, it gives every trainable
parameter a zero gradient, sets each group's `lr` (where a group has one; a tensor rate becomes a zero tensor) to
0, calls `step()` once, puts the rates back and clears the gradients. Read in PyTorch 2.6.0's and 2.15.0's
source, the same text, called from `_get_optim_state_dict` and `_load_optim_state_dict`. With automatic steps
that call was recorded as a step: a row at learning rate 0, the real steps numbered one higher, and at a restore
a false `resume_incomplete` (`optimizer/empty`), since the step after the load saw the optimizer before PyTorch
loaded it. `_NamedOptimizer.init_state` in `torch.distributed.optim.named_optimizer` (the same body in 2.6.0 and
2.15.0) does the same with the rates left as they are, and was recorded as a step with gradient norm 0.

TensorQuill now recognises these two functions of PyTorch's by name: a frame whose module and function are one of
them within a few frames of the optimizer's step wrapper (room for a scheduler's wrapper and a subclass's own
`step`; `init_state` is two frames above the inner optimizer's wrapper, three under a scheduler's). Its three
optimizer hooks then return before doing anything: no step, no read, no lead, no snapshot, no ownership. Nothing
else separates the call from a real step whose zero gradients were assigned by hand with no backward pass (the
pair in `test_the_checkpoints_initialising_call_is_not_a_step_and_a_step_with_gradients_set_by_hand_is`): no rate
(the caller's own optimizer may have none) and no gradient value may be read on the training thread. So a library
that initialises an optimizer the same way from a function of its own is not recognised and its call is still
counted as a step, as `_initialise_by_hand` here is.

A plain PyTorch loop and `torch.distributed.checkpoint` (and `_NamedOptimizer`) make every call here. The
references: for a restore, the same run restored with `load_state_dict`; for a save, the same script under manual steps, because PyTorch's
initialisation leaves Adam a step count, so a run that saves before its first step trains differently from one
that does not, with or without TensorQuill; for a stateless optimizer, which PyTorch's initialisation does not
change, the run with no save at all. Records are compared field for field, `ts` and `attempt` left out.

The deliberate breaks were made in `capture_step.py` and taken out again (Dec 16, 2026, macOS, CPU, PyTorch
2.15.0, Python 3.12; 74 tests here):

- the fix taken out (`_initialising_state` always False): 57 fail, every test here but the 17 that must hold
  either way: manual steps (9, and the named optimizer's manual row), a save where PyTorch returns early (2, and
  the `accumulating` row), the scaler row with the save in the middle, PyTorch's own effect, the warm-up at 0,
  and the incomplete checkpoint restored with `load_state_dict`;
- `init_state` left out of the functions recognised: the three rows of
  `test_the_named_optimizers_init_state_is_not_a_step` fail;
- the rule widened to drop every step whose groups all have learning rate 0: one fails,
  `test_a_real_step_at_learning_rate_zero_is_still_recorded`;
- the frame walk cut to the step wrapper's caller alone: the scheduler and subclass rows fail.

The manual rows compare against a stand-in, so the same manual runs (every optimizer here, a save before the
first step and in the middle, both save functions, full capture with a weight check at every step: 28 runs; and
the three named-optimizer runs) were also written once with TensorQuill before this change and once after, the same day: the records are the
same, `ts` and `attempt` left out. The one manual difference is held by
`test_an_optimizer_only_initialised_by_the_checkpoint_is_not_one_seen_stepping`.

Nothing here has run on a GPU or on the declared floors (Python 3.11, PyTorch 2.6) on this machine.
"""

from __future__ import annotations

import copy
import json
import threading
import time
import warnings

import pytest
import torch
import torch.distributed.checkpoint.state_dict as checkpoint_state
from torch import nn

import tensorquill

RUN = "init-state"
DIM, BATCH = 8, 4


class Plain(torch.optim.Optimizer):
    """A caller's own optimizer that keeps no state and whose groups have no `lr`."""

    def __init__(self, params, rate: float = 0.01) -> None:
        super().__init__(params, {})
        self.rate = rate

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.add_(p.grad, alpha=-self.rate)
        return loss


OPTIMIZERS = {
    "adam": (lambda p: torch.optim.Adam(p, lr=0.01), False),
    "adamw": (lambda p: torch.optim.AdamW(p, lr=0.01), False),
    "sgd": (lambda p: torch.optim.SGD(p, lr=0.01), False),
    "sgd_momentum": (lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9), False),
    "sgd_closure": (lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9), True),
    "plain": (lambda p: Plain(p), False),
    "adam_tensor_lr": (lambda p: torch.optim.Adam(p, lr=torch.tensor(0.01), foreach=False), False),
}


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(DIM, DIM), nn.ReLU(), nn.Linear(DIM, 1))


def _train_step(model, opt, closure: bool, session=None) -> None:
    x = torch.randn(BATCH, DIM)

    def loss_of():
        opt.zero_grad()
        loss = model(x).pow(2).mean()
        loss.backward()
        return loss

    if closure:
        opt.step(loss_of)
    else:
        loss_of()
        opt.step()
    if session is not None and not session.auto_step:
        session.step(lr=[g["lr"] for g in opt.param_groups if "lr" in g] or None)


def _rows(records) -> list[dict]:
    """The records with their times left out (`ts`, and `attempt`, which is a time too)."""
    return [{k: v for k, v in r.items() if k not in ("ts", "attempt")} for r in records]


def _saved(name: str, steps: int = 3):
    """A model and optimizer trained `steps` steps without TensorQuill: the model's state, the optimizer's own
    `state_dict()` and the distributed checkpoint's form of it."""
    make, closure = OPTIMIZERS[name]
    model = _model()
    opt = make(model.parameters())
    for _ in range(steps):
        _train_step(model, opt, closure)
    return copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict()), copy.deepcopy(
        checkpoint_state.get_optimizer_state_dict(model, opt)
    )


def _resumed(name: str, restore: str, start: int = 3, steps: int = 3, **init) -> list[dict]:
    make, closure = OPTIMIZERS[name]
    model_state, plain_state, dcp_state = _saved(name, start)
    model = _model()
    model.load_state_dict(model_state)
    opt = make(model.parameters())
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, run_id=RUN, sink=sink, every=1, heartbeat_seconds=None, start_step=start, **init)
    if restore == "load_state_dict":
        opt.load_state_dict(plain_state)
    elif restore == "set_optimizer_state_dict":
        checkpoint_state.set_optimizer_state_dict(model, opt, optim_state_dict=dcp_state)
    else:
        checkpoint_state.set_state_dict(model, opt, model_state_dict=model_state, optim_state_dict=dcp_state)
    torch.manual_seed(100)
    for _ in range(steps):
        _train_step(model, opt, closure, session)
    session.close()
    return sink.records


@pytest.mark.parametrize("restore", ["set_optimizer_state_dict", "set_state_dict"])
@pytest.mark.parametrize("name", list(OPTIMIZERS))
def test_a_restore_through_the_distributed_checkpoint_records_what_load_state_dict_records(name, restore):
    reference = _resumed(name, "load_state_dict")
    assert [r["step"] for r in reference] == [3, 4, 5]
    assert _rows(_resumed(name, restore)) == _rows(reference)


def _initialise_by_hand(opt) -> None:
    """What `_init_optim_state` does, from a function of the caller's own: not recognised, so as before."""
    if opt.state or any(p.grad is not None for g in opt.param_groups for p in g["params"]):
        return
    for group in opt.param_groups:
        for p in group["params"]:
            if p.requires_grad:
                p.grad = torch.zeros_like(p)
    rates = [group["lr"] for group in opt.param_groups if "lr" in group]
    for group in opt.param_groups:
        if "lr" in group:
            group["lr"] = 0.0
    opt.step(closure=None)
    for group in opt.param_groups:
        if "lr" in group:
            group["lr"] = rates.pop(0)
    opt.zero_grad(set_to_none=True)


def _save(how: str, model, opt) -> None:
    if how == "get_optimizer_state_dict":
        checkpoint_state.get_optimizer_state_dict(model, opt)
    elif how == "get_state_dict":
        checkpoint_state.get_state_dict(model, opt)
    elif how == "by_hand":
        _initialise_by_hand(opt)
    elif how == "state_dict":
        opt.state_dict()


class Sub(torch.optim.AdamW):
    """An optimizer whose own `step` calls the parent's, so the step hooks run twice, nested, once `AdamW.step` is
    wrapped too, which PyTorch does when the first `AdamW` is made."""

    def step(self, closure=None):
        return super().step(closure)


def _run(name="adamw", *, steps_by="auto", save=None, at="before", steps=3, warmup=None, make=None,
         sink=None, **init) -> list[dict]:
    """`steps` steps of a plain loop, with `save` made before the first step (`at="before"`) or after the
    second step's `zero_grad` (`at="middle"`). `warmup` is a `LambdaLR` factor, built before the save."""
    model = _model()
    maker, closure = OPTIMIZERS[name] if make is None else (make, False)
    opt = maker(model.parameters())
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, warmup) if warmup is not None else None
    sink = tensorquill.MemorySink() if sink is None else sink
    session = tensorquill.init(model, run_id=RUN, sink=sink, every=1, heartbeat_seconds=None,
                               auto_step=steps_by == "auto", **init)
    torch.manual_seed(100)
    if save is not None and at == "before":
        _save(save, model, opt)
    for i in range(steps):
        _train_step(model, opt, closure, session)
        if scheduler is not None:
            scheduler.step()
        if save is not None and at == "middle" and i == 1:
            opt.zero_grad()
            _save(save, model, opt)
    session.close()
    return sink.records


def test_the_checkpoints_initialising_call_is_not_a_step_and_a_step_with_gradients_set_by_hand_is():
    """The pair no rate or gradient value tells apart: the caller's own optimizer with no `lr` in its groups,
    stepped once by the distributed checkpoint with zero gradients it set, and the same optimizer stepped once
    by the caller with zero gradients assigned by hand and no backward pass."""
    model = _model()
    opt = Plain(model.parameters())
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, run_id=RUN, sink=sink, every=1, heartbeat_seconds=None)
    checkpoint_state.get_optimizer_state_dict(model, opt)
    session.close()
    assert sink.records == []

    model = _model()
    opt = Plain(model.parameters())
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, run_id=RUN, sink=sink, every=1, heartbeat_seconds=None)
    _initialise_by_hand(opt)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    session.close()
    assert [r["step"] for r in sink.records] == [0, 1]
    assert [r["grad_norm"] for r in sink.records] == [0.0, pytest.approx(9.0)]


@pytest.mark.parametrize("save", ["get_optimizer_state_dict", "get_state_dict"])
@pytest.mark.parametrize("name", list(OPTIMIZERS))
def test_a_save_before_the_first_step_records_what_manual_steps_record(name, save):
    reference = _run(name, steps_by="manual", save=save)
    assert [r["step"] for r in reference] == [0, 1, 2]
    assert _rows(_run(name, save=save)) == _rows(reference)


@pytest.mark.parametrize("save", ["get_optimizer_state_dict", "get_state_dict"])
@pytest.mark.parametrize("name", ["sgd", "plain"])
def test_a_save_in_the_middle_of_a_run_records_what_manual_steps_record(name, save):
    reference = _run(name, steps_by="manual", save=save, at="middle", steps=4)
    assert [r["step"] for r in reference] == [0, 1, 2, 3]
    assert _rows(_run(name, save=save, at="middle", steps=4)) == _rows(reference)


@pytest.mark.parametrize("how", ["scheduler", "subclass"])
def test_a_save_is_recognised_through_a_schedulers_wrapper_and_a_subclasss_own_step(how):
    kind = {"warmup": lambda s: (s + 1) / 3} if how == "scheduler" else {"make": lambda p: Sub(p, lr=0.01)}
    torch.optim.AdamW([nn.Parameter(torch.zeros(1))])
    reference = _run(steps_by="manual", save="get_optimizer_state_dict", **kind)
    assert [r["step"] for r in reference] == [0, 1, 2]
    assert _rows(_run(save="get_optimizer_state_dict", **kind)) == _rows(reference)


def _named_run(steps_by="auto", *, init_state="init_state", scheduler=None, steps=3) -> list[dict]:
    """`steps` steps through PyTorch's `_NamedOptimizer` around SGD with momentum, its state initialised first
    by `init_state` (zero gradients it sets itself, then `step`, rates left as they are), or by the same body
    from a function of the caller's own (`init_state="by_hand"`), which is not recognised. `scheduler` puts a
    scheduler's wrapper on the named optimizer's `step` ("named") or on the inner optimizer's ("inner")."""
    from torch.distributed.optim.named_optimizer import _NamedOptimizer

    model = _model()
    named = _NamedOptimizer(model.named_parameters(), torch.optim.SGD, lr=0.01, momentum=0.9)
    if scheduler is not None:
        torch.optim.lr_scheduler.LambdaLR(named if scheduler == "named" else named._optimizer, lambda s: 1.0)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, run_id=RUN, sink=sink, every=1, heartbeat_seconds=None,
                               auto_step=steps_by == "auto")
    torch.manual_seed(100)
    if init_state == "init_state":
        named.init_state()
    else:
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        named.step(closure=None)
    for _ in range(steps):
        model.zero_grad()
        model(torch.randn(BATCH, DIM)).pow(2).mean().backward()
        named.step()
        if not session.auto_step:
            session.step(lr=[g["lr"] for g in named.param_groups])
    session.close()
    return sink.records


@pytest.mark.parametrize("scheduler", [None, "named", "inner"])
def test_the_named_optimizers_init_state_is_not_a_step(scheduler):
    """PyTorch's other function that steps an optimizer only to initialise it: `_NamedOptimizer.init_state` in
    `torch.distributed.optim.named_optimizer`, two frames above the inner optimizer's step wrapper, three under a
    scheduler's wrapper on either optimizer."""
    reference = _named_run("manual", scheduler=scheduler)
    assert [r["step"] for r in reference] == [0, 1, 2]
    assert _rows(_named_run(scheduler=scheduler)) == _rows(reference)


def test_the_named_optimizers_init_state_changes_nothing_under_manual_steps():
    reference = _named_run("manual", init_state="by_hand")
    assert [r["step"] for r in reference] == [0, 1, 2]
    assert _rows(_named_run("manual")) == _rows(reference)


def _attempt(sink, start, steps, *, complete, state=None, restore=None, save_at=None):
    """One attempt of a run in two: a save after step `save_at`, or a restore at the start, recorded with
    `session.checkpoint`. A complete checkpoint holds the model, the optimizer, the RNG state and the data
    position, and the loop says its data with `session.data`."""
    torch.manual_seed(start)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    session = tensorquill.init(model, run_id=RUN, sink=sink, heartbeat_seconds=None, every=1, start_step=start)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    kept, position = None, start
    if state is not None:
        state = copy.deepcopy(state)
        session.checkpoint(state, event="load", model_state=state["model"])
        model.load_state_dict(state["model"])
        if restore == "set_optimizer_state_dict":
            checkpoint_state.set_optimizer_state_dict(model, opt, optim_state_dict=state["dcp"])
        elif restore == "set_state_dict":
            checkpoint_state.set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["dcp"])
        else:
            opt.load_state_dict(state["optimizer"])
        if complete:
            torch.set_rng_state(state["rng"])
            position = state["sampler"]["position"]
    for step in range(start, start + steps):
        if complete:
            session.data(list(range(position * 4, position * 4 + 4)), epoch=0, shuffle=False)
        position += 1
        opt.zero_grad()
        (model(torch.randn(8, 4)) - torch.randn(8, 2)).pow(2).mean().backward()
        opt.step()
        if step == save_at:
            kept = {"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "dcp": checkpoint_state.get_optimizer_state_dict(model, opt)}
            if complete:
                kept.update(sampler={"position": position}, rng=torch.get_rng_state())
            kept = copy.deepcopy(kept)
            session.checkpoint(kept, event="save")
    session.close()
    return kept


def _two_attempts(restore, complete):
    sink = tensorquill.MemorySink()
    kept = _attempt(sink, 0, 10, complete=complete, save_at=9)
    _attempt(sink, 10, 6, complete=complete, state=kept, restore=restore)
    return sink.records, tensorquill.build_evidence(sink.records)


def _findings(evidence, kind="resume_incomplete"):
    return [
        [(f.get("component"), f.get("finding")) for c in i.get("changes", []) for f in c.get("findings", [])]
        for i in evidence["incidents"] if i["kind"] == kind
    ]


@pytest.mark.parametrize("restore", ["set_optimizer_state_dict", "set_state_dict"])
def test_a_resume_from_a_complete_checkpoint_through_the_distributed_checkpoint_is_judged_as_load_state_dicts(restore):
    records, evidence = _two_attempts("load_state_dict", complete=True)
    assert [r["step"] for r in records] == list(range(16))
    assert _findings(evidence) == []
    assert "resume_lr" not in [n.get("check") for n in evidence.get("not_checked", [])]

    dcp_records, dcp_evidence = _two_attempts(restore, complete=True)
    assert _rows(dcp_records) == _rows(records)
    assert dcp_records[10]["step"] == 10 and dcp_records[10]["lr"] == [1e-3]
    assert [i["kind"] for i in dcp_evidence["incidents"]] == [i["kind"] for i in evidence["incidents"]]
    assert _findings(dcp_evidence) == []
    assert "resume_lr" not in [n.get("check") for n in dcp_evidence.get("not_checked", [])]


@pytest.mark.parametrize("restore", ["load_state_dict", "set_optimizer_state_dict"])
def test_an_incomplete_checkpoint_still_reads_as_one_through_either_restore(restore):
    _, evidence = _two_attempts(restore, complete=False)
    assert _findings(evidence) == [[("rng", "missing"), ("data", "missing")]]


@pytest.mark.parametrize("save", ["get_optimizer_state_dict", "get_state_dict"])
@pytest.mark.parametrize("name", ["sgd", "plain"])
def test_nothing_of_the_initialising_call_reaches_the_next_steps_record_or_a_detectors_baseline(name, save):
    """A stateless optimizer is initialised at every save made while the gradients are cleared, and the
    initialisation changes nothing in its training, so the run with saves is the run without them: every field
    of full capture (gradient norms, updates, weights) and what the detectors make of them."""
    reference = _run(name, steps=6, capture="full", weights=1)
    with_saves = _run(name, save=save, at="middle", steps=6, capture="full", weights=1)
    assert [r["step"] for r in reference] == list(range(6))
    assert _rows(with_saves) == _rows(reference)
    judged, expected = tensorquill.build_evidence(with_saves), tensorquill.build_evidence(reference)
    assert judged["incidents"] == expected["incidents"]
    assert judged.get("not_checked") == expected.get("not_checked")


@pytest.mark.parametrize("save", ["get_optimizer_state_dict", "get_state_dict"])
def test_a_save_where_pytorch_returns_early_because_the_optimizer_holds_state_changes_nothing(save):
    assert _rows(_run("adamw", save=save, at="middle", steps=4)) == _rows(_run("adamw", steps=4))


def test_pytorchs_own_effect_of_a_save_before_the_first_step_is_left_as_it_is():
    """PyTorch's initialisation leaves Adam a step count and zero moments, with or without TensorQuill: the run
    under capture ends with the parameters and optimizer state of the same run without it."""

    def trained(captured):
        model = _model()
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        session = tensorquill.init(model, run_id=RUN, sink=tensorquill.MemorySink(), every=1,
                                   heartbeat_seconds=None) if captured else None
        torch.manual_seed(100)
        checkpoint_state.get_optimizer_state_dict(model, opt)
        for _ in range(3):
            _train_step(model, opt, False)
        if session is not None:
            session.close()
        return model, opt

    (model, opt), (plain_model, plain_opt) = trained(True), trained(False)
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), plain_model.parameters()))
    assert [float(s["step"]) for s in opt.state.values()] == [4.0] * 4
    for got, expected in zip(opt.state.values(), plain_opt.state.values()):
        assert all(torch.equal(got[k], expected[k]) for k in expected)


def test_a_real_step_at_learning_rate_zero_is_still_recorded():
    """The first step of a warm-up that starts at 0, with gradients from a backward pass."""
    rows = _run(warmup=lambda s: s / 3)
    assert [r["step"] for r in rows] == [0, 1, 2]
    assert rows[0]["lr"] == [0.0] and rows[0]["grad_norm"] > 0
    assert _rows(rows) == _rows(_run(steps_by="manual", warmup=lambda s: s / 3))


@pytest.mark.parametrize(
    "name, at", [(name, "before") for name in OPTIMIZERS] + [("sgd", "middle"), ("plain", "middle")]
)
def test_manual_steps_record_what_they_recorded_before(name, at):
    """Under manual steps the distributed checkpoint's call writes what the same call from a function of the
    caller's own writes, which TensorQuill does not recognise: as before this change. (Only a stateless optimizer
    is initialised in the middle of a run.)"""
    kind = {"save": "get_optimizer_state_dict", "at": at, "steps": 4, "capture": "full", "weights": 1,
            "steps_by": "manual"}
    reference = _run(name, **{**kind, "save": "by_hand"})
    assert [r["step"] for r in reference] == [0, 1, 2, 3]
    assert _rows(_run(name, **kind)) == _rows(reference)


@pytest.mark.parametrize("steps_by", ["auto", "manual"])
def test_an_optimizer_only_initialised_by_the_checkpoint_is_not_one_seen_stepping(steps_by):
    """The weight check's ownership is learnt from the optimizers seen stepping, by automatic steps and by
    manual ones alike. The second optimizer here is initialised by a save and never steps, so the parameters
    only it holds are reported as held by no optimizer that stepped."""
    model = _model()
    first = torch.optim.SGD(model[0].parameters(), lr=0.01)
    second = torch.optim.SGD(model[2].parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, run_id=RUN, sink=sink, every=1, heartbeat_seconds=None, weights=1,
                               auto_step=steps_by == "auto")
    checkpoint_state.get_optimizer_state_dict(model, second)
    for _ in range(2):
        _train_step(model, first, False, session)
    session.close()
    assert [r["optimizer_ownership"] for r in sink.records] == [
        {"state": "known", "unheld": ["2.weight", "2.bias"], "unheld_count": 2}
    ] * 2


def _pair(model):
    """Two optimizers on one model: AdamW, which keeps state, on the first layer, and SGD without momentum,
    which keeps none, on the last."""
    return torch.optim.AdamW(model[0].parameters(), lr=0.01), torch.optim.SGD(model[2].parameters(), lr=0.01)


def _pair_run(save=False, *, where="after_zero_grad", ends_step=None, scaler=False, sink=None, steps=4,
              keep=None, **init) -> list[dict]:
    """`steps` steps of a loop that steps both optimizers, the first one first. After the second step the
    distributed checkpoint saves the second optimizer's state (if `save`) where `where` says: after the
    gradients were cleared, from another thread at that point, or between a backward pass and the steps; or
    before the first step."""
    model = _model()
    first, second = _pair(model)
    grad_scaler = torch.amp.GradScaler("cpu", init_scale=1024.0) if scaler else None
    sink = tensorquill.MemorySink() if sink is None else sink
    session = tensorquill.init(model, run_id=RUN, sink=sink, every=1, heartbeat_seconds=None, scaler=grad_scaler,
                               ends_step={"first": first, "second": second}.get(ends_step), **init)
    if keep is not None:
        keep.append(session)
    torch.manual_seed(100)
    raised = []

    def saving():
        try:
            if save:
                checkpoint_state.get_optimizer_state_dict(model, second)
        except BaseException as error:  # noqa: BLE001
            raised.append(error)

    if where == "before_the_first_step":
        saving()
    for i in range(steps):
        first.zero_grad()
        second.zero_grad()
        loss = model(torch.randn(BATCH, DIM)).pow(2).mean()
        (grad_scaler.scale(loss) if scaler else loss).backward()
        if i == 1 and where == "between_backward_and_step":
            saving()
        for opt in (first, second):
            grad_scaler.step(opt) if scaler else opt.step()
        if scaler:
            grad_scaler.update()
        if i == 1 and where in ("after_zero_grad", "thread"):
            first.zero_grad()
            second.zero_grad()
            if where == "thread":
                worker = threading.Thread(target=saving)
                worker.start()
                worker.join()
            else:
                saving()
    session.close()
    assert raised == []
    return sink.records


@pytest.mark.parametrize("restore", ["set_optimizer_state_dict", "set_state_dict"])
def test_two_optimizers_restored_through_the_checkpoint_keep_the_lead_and_count_of_load_state_dict(restore):
    """Both optimizers are initialised by the restore, the follower too; the steps and which optimizer leads
    (whose rate and gradients the row holds) are as in the run restored with `load_state_dict`."""

    def pair(model):
        return torch.optim.AdamW(model[0].parameters(), lr=0.01), torch.optim.SGD(
            model[2].parameters(), lr=0.01, momentum=0.9
        )

    def resumed(how):
        torch.manual_seed(0)
        model = _model()
        first, second = pair(model)
        for _ in range(3):
            for opt in (first, second):
                opt.zero_grad()
            model(torch.randn(BATCH, DIM)).pow(2).mean().backward()
            first.step()
            second.step()
        model_state = copy.deepcopy(model.state_dict())
        plain = [copy.deepcopy(first.state_dict()), copy.deepcopy(second.state_dict())]
        dcp = copy.deepcopy(checkpoint_state.get_optimizer_state_dict(model, (first, second)))
        model = _model()
        model.load_state_dict(model_state)
        first, second = pair(model)
        sink = tensorquill.MemorySink()
        session = tensorquill.init(model, run_id=RUN, sink=sink, every=1, heartbeat_seconds=None, start_step=3)
        if how == "load_state_dict":
            first.load_state_dict(plain[0])
            second.load_state_dict(plain[1])
        elif how == "set_optimizer_state_dict":
            checkpoint_state.set_optimizer_state_dict(model, (first, second), optim_state_dict=dcp)
        else:
            checkpoint_state.set_state_dict(model, (first, second), model_state_dict=model_state, optim_state_dict=dcp)
        torch.manual_seed(100)
        for _ in range(3):
            for opt in (first, second):
                opt.zero_grad()
            model(torch.randn(BATCH, DIM)).pow(2).mean().backward()
            first.step()
            second.step()
        session.close()
        return sink.records

    reference = resumed("load_state_dict")
    assert [r["step"] for r in reference] == [3, 4, 5]
    assert _rows(resumed(restore)) == _rows(reference)


@pytest.mark.parametrize(
    "where, kind",
    [
        ("after_zero_grad", {}),
        ("after_zero_grad", {"ends_step": "second"}),
        ("after_zero_grad", {"ends_step": "first"}),
        ("after_zero_grad", {"scaler": True}),
        ("before_the_first_step", {"scaler": True}),
        ("before_the_first_step", {}),
        ("thread", {}),
        ("between_backward_and_step", {}),
    ],
    ids=["lead_and_follower", "ended_by_the_initialised_one", "ended_by_the_other", "scaler",
         "scaler_before_the_first_step", "follower_before_the_first_step", "from_a_thread", "accumulating"],
)
def test_one_optimizer_initialised_while_the_other_has_stepped_or_is_about_to_changes_no_record(where, kind):
    """The follower, which keeps no state, is initialised by a save after the second step, while the lead has
    stepped and holds state. Its initialisation changes nothing in training, so the records are those of the run
    with no save: in a session whose steps end at the lead's step, at a named optimizer's step (either one), or at
    a gradient scaler's update; with the save made from another thread while the training thread waits between
    steps; and with the save made between a backward pass and the steps, where PyTorch returns early because
    gradients exist. Before the first step the follower is initialised while the lead is about to step."""
    reference = _pair_run(**kind)
    assert [r["step"] for r in reference] == [0, 1, 2, 3]
    assert _rows(_pair_run(True, where=where, **kind)) == _rows(reference)


class FailingSink(tensorquill.MemorySink):
    """A sink whose first write waits until the test lets it go, then raises, as a disk that fills up."""

    def __init__(self) -> None:
        super().__init__()
        self.entered, self.release = threading.Event(), threading.Event()

    def write(self, records):
        self.entered.set()
        self.release.wait(20)
        raise OSError("disk gone")


def test_after_capture_stopped_the_count_of_steps_not_written_leaves_the_initialising_call_out():
    """The sink's first write fails, let go by the test while no step runs; the writer keeps the error and the next
    step that ends on the training thread turns it into the stop, from where steps are only counted (the hooks
    then do nothing). A save between that write and the next step ends no step, so it does not take the stop on
    itself: the stop comes at the next real step, and the step it names and the count are those of the run with no
    save. (Once stopped, the optimizer hooks do nothing, so with automatic steps no later call is counted at all.)"""

    def stopped(save):
        model = _model()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        sink = FailingSink()
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            session = tensorquill.init(model, run_id=RUN, sink=sink, every=1, heartbeat_seconds=None)
            for _ in range(2):
                _train_step(model, opt, False)
            assert sink.entered.wait(20)
            sink.release.set()
            deadline = time.monotonic() + 20
            while session._error is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert session._error is not None and not session._stopped
            opt.zero_grad()
            if save:
                checkpoint_state.get_optimizer_state_dict(model, opt)
            assert not session._stopped
            for _ in range(2):
                _train_step(model, opt, False)
            session.close()
        assert ["stopped capturing" in str(w.message) for w in said if "TensorQuill" in str(w.message)] == [True]
        return session._stop_step, session._next_step

    assert stopped(save=True) == stopped(save=False)


def _rank_worker(rank, store_path, out_dir):
    import torch.distributed as dist

    dist.init_process_group("gloo", store=dist.FileStore(store_path, 2), rank=rank, world_size=2)
    try:
        model = _model()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        sink = tensorquill.JsonlSink(f"{out_dir}/rank{rank}.jsonl")
        session = tensorquill.init(model, run_id=RUN, sink=sink, every=1, heartbeat_seconds=None)
        torch.manual_seed(100 + rank)
        checkpoint_state.get_optimizer_state_dict(model, opt)
        for i in range(4):
            _train_step(model, opt, False)
            if i == 1:
                opt.zero_grad()
                checkpoint_state.get_state_dict(model, opt)
        session.close()
    finally:
        dist.destroy_process_group()


def test_each_rank_records_the_trainers_step_numbers(tmp_path):
    """Two ranks in one process group, each saving through the distributed checkpoint before its first step and
    after its second: every rank's file holds the trainer's steps, the same on both."""
    if not torch.distributed.is_available():
        pytest.skip("needs torch.distributed")
    import torch.multiprocessing as mp

    context = mp.start_processes(_rank_worker, args=(str(tmp_path / "store"), str(tmp_path)), nprocs=2, join=False,
                                 start_method="spawn")
    deadline = time.monotonic() + 120
    try:
        while not context.join(timeout=0.5) and time.monotonic() < deadline:
            pass
    finally:
        alive = [p for p in context.processes if p.is_alive()]
        for process in alive:
            process.terminate()
    assert alive == [], "a rank had not finished 120 s after the spawn"
    for rank in (0, 1):
        rows = [json.loads(line) for line in (tmp_path / f"rank{rank}.jsonl").read_text().splitlines()]
        assert [(r["rank"], r["step"]) for r in rows] == [(rank, step) for step in range(4)]
