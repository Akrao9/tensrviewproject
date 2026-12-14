"""Gradient norms under `optimizer.step(closure)` are those of the gradient the closure formed.

With a closure the backward runs inside the step, and the capture used to read `.grad` after the step returned. PyTorch's
foreach SGD with Nesterov momentum adds `momentum * buf` into `.grad` in place during its step (1.9 times the gradient
on the first step at momentum 0.9), and foreach is the default on CUDA, so the norms recorded were not the gradient's.
PyTorch Lightning's automatic optimization steps with a closure on every step. The capture now reads when the closure
returns, before the optimizer changes anything (`_wrap_closure`). Run on CPU only (macOS, PyTorch 2.15 and 2.6).
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import textwrap
import weakref

import pytest
import torch
from torch import nn

import tensorquill

SGD = {"lr": 0.05, "momentum": 0.9, "nesterov": True, "foreach": True}


def _model(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))


def _norms(model: nn.Module, names=None) -> dict[str, float]:
    return {n: p.grad.norm().item() for n, p in model.named_parameters()
            if p.grad is not None and (names is None or n in names)}


def _same(recorded: list[dict], formed: list[dict]) -> None:
    assert len(recorded) == len(formed)
    for got, want in zip(recorded, formed):
        assert set(got) == set(want)
        for name, value in want.items():
            assert got[name] == pytest.approx(value, rel=1e-5), name


def _nesterov_run(by: str, capture: bool = True):
    model = _model()
    opt = torch.optim.SGD(model.parameters(), **SGD)
    sink, formed, x = tensorquill.MemorySink(), [], torch.randn(8, 4)

    def closure():
        opt.zero_grad()
        loss = model(x).pow(2).mean()
        loss.backward()
        formed.append(_norms(model))
        return loss

    session = tensorquill.init(model, sink=sink, weights=False, layers=(), heartbeat_seconds=None) if capture else None
    returned = []
    for _ in range(3):
        returned.append(opt.step(closure) if by == "position" else opt.step(closure=closure))
    if session is not None:
        session.close()
    return sink.records, formed, returned, [p.detach().clone() for p in model.parameters()]


@pytest.mark.parametrize("by", ["position", "keyword"])
def test_the_lead_records_the_gradient_its_closure_formed_and_training_is_untouched(by):
    records, formed, returned, params = _nesterov_run(by)
    _, _, returned_off, params_off = _nesterov_run(by, capture=False)
    _same([r["grad_norms"] for r in records], formed)
    assert all(isinstance(loss, torch.Tensor) for loss in returned)
    assert [loss.item() for loss in returned] == [loss.item() for loss in returned_off]
    assert all(torch.equal(a, b) for a, b in zip(params, params_off))


def test_an_optimizer_that_steps_after_the_step_ended_records_what_its_closure_formed():
    model = _model()
    first, second = model[0], model[2]
    lead = torch.optim.AdamW(first.parameters(), lr=1e-3)
    follower = torch.optim.SGD(second.parameters(), **SGD)
    names = {"2.weight", "2.bias"}
    sink, formed, x = tensorquill.MemorySink(), [], torch.randn(8, 4)

    def closure():
        follower.zero_grad()
        loss = model(x).pow(2).mean()
        loss.backward()
        formed.append(_norms(model, names))
        return loss

    with tensorquill.init(model, sink=sink, weights=False, layers=(), heartbeat_seconds=None):
        for _ in range(3):
            lead.zero_grad()
            model(x).pow(2).mean().backward()
            lead.step()
            follower.step(closure)
    _same([{n: r["grad_norms"][n] for n in names} for r in sink.records], formed)


def test_an_optimizer_that_takes_the_lead_after_a_closure_step_records_what_its_closure_formed():
    model = _model()
    sink, formed, x = tensorquill.MemorySink(), [], torch.randn(8, 4)
    old = torch.optim.SGD(model.parameters(), **SGD)
    new = torch.optim.SGD(model[0].parameters(), **SGD)

    def step(opt):
        def closure():
            model.zero_grad()
            loss = model(x).pow(2).mean()
            loss.backward()
            formed.append(_norms(model))
            return loss

        opt.step(closure)

    with tensorquill.init(model, sink=sink, weights=False, layers=(), heartbeat_seconds=None):
        for _ in range(2):
            step(old)
        for _ in range(2):
            step(new)
    assert [r["step"] for r in sink.records] == [0, 1, 2, 3]
    _same([r["grad_norms"] for r in sink.records], formed)


def _compiled_run(capture: bool, whole: bool, steps: int = 3):
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    model = _model()
    compiled = model if whole else torch.compile(model, backend="eager")
    opt = torch.optim.SGD(model.parameters(), **SGD)
    sink, formed, x = tensorquill.MemorySink(), [], torch.randn(8, 4)

    named = list(model.named_parameters())
    kept = [torch.zeros_like(p) for _, p in named]

    def closure():
        opt.zero_grad()
        loss = compiled(x).pow(2).mean()
        loss.backward()
        for keep, (_, p) in zip(kept, named):
            keep.copy_(p.grad)
        return loss

    def train_step():
        return opt.step(closure)

    step = torch.compile(train_step, backend="eager") if whole else train_step
    session = tensorquill.init(model, sink=sink, weights=False, layers=(), heartbeat_seconds=None) if capture else None
    for _ in range(steps):
        step()
        formed.append({n: keep.norm().item() for keep, (n, _) in zip(kept, named)})
    if session is not None:
        session.close()
    seen = {"frames": dict(counters["frames"]), "graph_break": dict(counters["graph_break"]),
            "recompiles": dict(counters["recompiles"]), "graphs": counters["stats"]["unique_graphs"]}
    torch._dynamo.reset()
    return sink.records, formed, seen, [p.detach().clone() for p in model.parameters()]


def test_a_model_compiled_inside_the_closure_compiles_as_without_capture():
    _, _, seen_off, params_off = _compiled_run(False, whole=False)
    records, formed, seen, params = _compiled_run(True, whole=False)
    assert seen == seen_off
    assert seen["frames"].get("ok", 0) >= 1 and not seen["graph_break"]
    _same([r["grad_norms"] for r in records], formed)
    assert all(torch.equal(a, b) for a, b in zip(params, params_off))


def test_a_compiled_step_still_compiles_the_closures_forward():
    """The whole `opt.step(closure)` inside a compiled function: the closure's forward is compiled into as many graphs
    as without capture, with no recompile. The capture's global step hooks were graph breaks there before this change
    too, so Dynamo looks at fewer frames than with no session, and the frame and break counts are not compared with
    capture off; they must not grow with the steps taken, as a recompile at every step would make them (the closure is
    wrapped afresh at each step). The first compile in a process looks at more frames, so capture off runs first."""
    _, _, seen_off, params_off = _compiled_run(False, whole=True)
    records, formed, seen, params = _compiled_run(True, whole=True)
    _, _, seen_longer, _ = _compiled_run(True, whole=True, steps=12)
    assert seen["graphs"] == seen_off["graphs"] >= 1
    assert seen["recompiles"] == seen_off["recompiles"]
    assert seen_longer["frames"] == seen["frames"] and seen_longer["graphs"] == seen["graphs"]
    _same([r["grad_norms"] for r in records], formed)
    assert all(torch.equal(a, b) for a, b in zip(params, params_off))


def _lbfgs_run(capture: bool):
    model = _model()
    extra = nn.Linear(4, 2)
    opt = torch.optim.LBFGS([*model.parameters(), *extra.parameters()], lr=0.5, max_iter=4)
    sink, formed, x, calls = tensorquill.MemorySink(), [], torch.randn(8, 4), []
    holder = nn.ModuleDict({"model": model, "extra": extra})

    def closure():
        opt.zero_grad()
        loss = model(x).pow(2).mean()
        if not calls or calls[-1] != len(formed):
            loss = loss + extra(x).pow(2).mean()
        calls.append(len(formed))
        loss.backward()
        return loss

    session = tensorquill.init(holder, sink=sink, weights=False, layers=(), heartbeat_seconds=None) if capture else None
    for _ in range(2):
        calls.clear()
        opt.step(closure)
        formed.append(_norms(holder))
    if session is not None:
        session.close()
    return sink.records, formed, len(calls), [p.detach().clone() for p in holder.parameters()]


def test_lbfgs_records_the_last_closure_calls_gradient_and_its_parameters_are_unchanged():
    records, formed, calls, params = _lbfgs_run(True)
    _, _, _, params_off = _lbfgs_run(False)
    assert calls > 1
    assert all(not name.startswith("extra.") for name in formed[0])
    _same([r["grad_norms"] for r in records], formed)
    assert all(torch.equal(a, b) for a, b in zip(params, params_off))


def test_a_closure_that_raises_goes_on_unchanged_and_the_next_step_is_read_as_formed():
    model = _model()
    opt = torch.optim.SGD(model.parameters(), **SGD)
    sink, formed, x = tensorquill.MemorySink(), [], torch.randn(8, 4)
    raised = RuntimeError("from the closure")

    def failing():
        opt.zero_grad()
        (model(x).pow(2).mean() * 1000).backward()
        raise raised

    def closure():
        opt.zero_grad()
        loss = model(x).pow(2).mean()
        loss.backward()
        formed.append(_norms(model))
        return loss

    with tensorquill.init(model, sink=sink, weights=False, layers=(), heartbeat_seconds=None) as session:
        with pytest.raises(RuntimeError) as caught:
            opt.step(failing)
        assert caught.value is raised
        for _ in range(2):
            opt.step(closure)
        assert not session._stopped
    assert [r["step"] for r in sink.records] == [0, 1]
    _same([r["grad_norms"] for r in sink.records], formed)


class _Ignores(torch.optim.Optimizer):
    """Steps on the gradient there before the step, never calls its closure, and doubles `.grad` in place first."""

    def __init__(self, params):
        super().__init__(params, {"lr": 0.1})

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                p.grad.mul_(2.0)
                p.add_(p.grad, alpha=-group["lr"])
        return None


def test_an_optimizer_that_never_calls_its_closure_is_read_after_its_step_as_before():
    model = _model()
    opt = _Ignores(model.parameters())
    sink, after, x = tensorquill.MemorySink(), [], torch.randn(8, 4)
    called = []
    with tensorquill.init(model, sink=sink, weights=False, layers=(), heartbeat_seconds=None):
        for _ in range(2):
            opt.zero_grad()
            model(x).pow(2).mean().backward()
            opt.step(lambda: called.append(1))
            after.append(_norms(model))
    assert not called
    _same([r["grad_norms"] for r in sink.records], after)


class _CallsWithArguments(torch.optim.Optimizer):
    """Calls its closure with arguments, then scales `.grad` in place before its update, as no PyTorch optimizer
    does: the read must not depend on which optimizer it is."""

    def __init__(self, params):
        super().__init__(params, {"lr": 0.01})

    def step(self, closure=None):
        with torch.enable_grad():
            loss = closure(3, scale=2.0)
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    p.grad.mul_(10.0)
                    p.add_(p.grad, alpha=-group["lr"])
        return loss


def test_a_closure_given_arguments_gets_them_and_its_gradient_is_recorded():
    model = _model()
    opt = _CallsWithArguments(model.parameters())
    sink, formed, given, x = tensorquill.MemorySink(), [], [], torch.randn(8, 4)

    def closure(times, *, scale):
        given.append((times, scale))
        opt.zero_grad()
        loss = model(x).pow(2).mean() * scale
        loss.backward()
        formed.append(_norms(model))
        return loss

    with tensorquill.init(model, sink=sink, weights=False, layers=(), heartbeat_seconds=None):
        for _ in range(2):
            returned = opt.step(closure)
            assert isinstance(returned, torch.Tensor)
    assert given == [(3, 2.0), (3, 2.0)]
    _same([r["grad_norms"] for r in sink.records], formed)


@pytest.mark.parametrize("where", ["before-the-step", "inside-the-closure"])
def test_a_read_by_hand_is_kept(where):
    """`record_grads()` before `step(closure)`, or inside the closure before it clips: the read by hand is the
    record's, not the gradient the closure returns with."""
    model = _model()
    opt = torch.optim.SGD(model.parameters(), **SGD)
    sink, by_hand, x = tensorquill.MemorySink(), [], torch.randn(8, 4)

    with tensorquill.init(model, sink=sink, weights=False, layers=(), heartbeat_seconds=None) as session:
        def closure():
            opt.zero_grad()
            loss = model(x).pow(2).mean() * 7.0
            loss.backward()
            if where == "inside-the-closure":
                session.record_grads()
                by_hand.append(_norms(model))
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1e-3)
            return loss

        for _ in range(2):
            if where == "before-the-step":
                opt.zero_grad()
                model(x).pow(2).mean().backward()
                session.record_grads()
                by_hand.append(_norms(model))
            opt.step(closure)
    _same([r["grad_norms"] for r in sink.records], by_hand)


def test_a_read_by_hand_in_a_later_closure_call_is_kept():
    """LBFGS calls its closure several times in one step; a read by hand on the second call, before the closure clips,
    is the record's, though the capture read on the first call and the later calls clip."""
    model = _model()
    opt = torch.optim.LBFGS(model.parameters(), lr=0.5, max_iter=4)
    sink, by_hand, calls, x = tensorquill.MemorySink(), [], [], torch.randn(8, 4)

    with tensorquill.init(model, sink=sink, weights=False, layers=(), heartbeat_seconds=None) as session:
        def closure():
            calls.append(1)
            opt.zero_grad()
            loss = model(x).pow(2).mean()
            loss.backward()
            if len(calls) == 2:
                session.record_grads()
                by_hand.append(_norms(model))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1e-2)
            return loss

        opt.step(closure)
    assert len(calls) > 2
    _same([r["grad_norms"] for r in sink.records], by_hand)


def test_a_read_in_the_closure_that_raises_stops_capture_once_and_training_goes_on(monkeypatch):
    def run(capture):
        model = _model()
        opt = torch.optim.SGD(model.parameters(), **SGD)
        x = torch.randn(8, 4)

        def closure():
            opt.zero_grad()
            loss = model(x).pow(2).mean()
            loss.backward()
            return loss

        session = tensorquill.init(model, sink=tensorquill.MemorySink(), weights=False, layers=(),
                                   heartbeat_seconds=None) if capture else None
        if session is not None:
            def broken(*args, **kwargs):
                raise RuntimeError("read broke")

            monkeypatch.setattr(session, "_read_lead_grads", broken)
        losses = [opt.step(closure).item() for _ in range(3)]
        if session is not None:
            assert session._stopped
            session.close()
        return losses, [p.detach().clone() for p in model.parameters()]

    with pytest.warns(RuntimeWarning, match="read broke") as said:
        losses, params = run(True)
    assert sum("read broke" in str(w.message) for w in said) == 1
    losses_off, params_off = run(False)
    assert losses == losses_off
    assert all(torch.equal(a, b) for a, b in zip(params, params_off))


def _closure_steps(session_holder: list, raising: bool):
    model = _model()
    lead = torch.optim.SGD(model[0].parameters(), **SGD)
    follower = torch.optim.SGD(model[2].parameters(), **SGD)
    x = torch.randn(8, 4)
    session_holder.append(tensorquill.init(model, sink=tensorquill.MemorySink(), weights=False, layers=(),
                                           heartbeat_seconds=None))

    def closure():
        model.zero_grad()
        loss = model(x).pow(2).mean()
        loss.backward()
        return loss

    def failing():
        closure()
        raise RuntimeError("from the closure")

    for _ in range(2):
        lead.step(closure)
        follower.step(closure)
    if raising:
        try:
            lead.step(failing)
        except RuntimeError:
            pass
    return weakref.ref(lead), weakref.ref(follower), weakref.ref(closure), weakref.ref(failing)


@pytest.mark.parametrize("raising", [False, True], ids=["ended", "a-closure-raised"])
def test_a_session_that_saw_closure_steps_holds_none_of_them_and_is_freed_without_a_collection(raising):
    """With the collector off only reference counts free an object, so a cycle through the session (a bound method of
    it kept on it) or a step's optimizer or closure kept by it after the step, also after a step whose closure raised,
    shows here: the lead optimizer and the closures are gone once the loop lets go of them, with the session still open,
    and the session is gone once closed and let go of, and with it the follower. The follower is held until the lead's
    next step by the list of optimizers that stepped since the lead's last step (`_others_at_lead`), as before
    closures were read inside the step."""
    was = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        held: list = []
        lead, follower, closure, failing = _closure_steps(held, raising)
        assert [lead(), closure(), failing()] == [None, None, None]
        session = held.pop()
        session.close()
        gone = weakref.ref(session)
        del session
        assert gone() is None
        assert follower() is None
    finally:
        if was:
            gc.enable()


def test_two_sessions_on_two_models_each_record_what_their_closure_formed():
    runs = []
    for seed in (0, 1):
        model = _model(seed)
        runs.append((model, torch.optim.SGD(model.parameters(), **SGD), tensorquill.MemorySink(), []))
    x = torch.randn(8, 4)
    sessions = [tensorquill.init(model, sink=sink, weights=False, layers=(), heartbeat_seconds=None)
                for model, _, sink, _ in runs]
    try:
        for _ in range(3):
            for model, opt, _, formed in runs:
                def closure(model=model, opt=opt, formed=formed):
                    opt.zero_grad()
                    loss = model(x).pow(2).mean()
                    loss.backward()
                    formed.append(_norms(model))
                    return loss

                opt.step(closure)
    finally:
        for session in sessions:
            session.close()
    for _, _, sink, formed in runs:
        _same([r["grad_norms"] for r in sink.records], formed)


def test_closure_steps_under_warnings_as_errors(tmp_path):
    """A leading LBFGS and a following foreach Nesterov SGD, both stepped with closures, under `python -W error`. Without
    NumPy, importing PyTorch itself warns ("Failed to initialize NumPy"), so that one warning is let through."""
    script = tmp_path / "run.py"
    script.write_text(textwrap.dedent("""
        import torch
        from torch import nn
        import tensorquill

        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
        x = torch.randn(8, 4)
        sgd = torch.optim.SGD(model[2].parameters(), lr=0.05, momentum=0.9, nesterov=True, foreach=True)
        lbfgs = torch.optim.LBFGS(model[0].parameters(), lr=0.5, max_iter=3)
        sink, formed, last = tensorquill.MemorySink(), [], []

        def closure():
            model.zero_grad()
            loss = model(x).pow(2).mean()
            loss.backward()
            formed.append({n: p.grad.norm().item() for n, p in model.named_parameters() if n.startswith("2.")})
            return loss

        with tensorquill.init(model, sink=sink, weights=False, layers=(), heartbeat_seconds=None, quiet=True):
            for _ in range(3):
                lbfgs.step(closure)
                sgd.step(closure)
                last.append(formed[-1])
        assert len(sink.records) == 3
        for record, want in zip(sink.records, last):
            for name, value in want.items():
                assert abs(record["grad_norms"][name] - value) <= 1e-5 * value, (name, record["grad_norms"], want)
        print("ok")
    """))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in [os.path.dirname(tensorquill.__path__[0]),
                                                                    os.environ.get("PYTHONPATH", "")] if p)}
    done = subprocess.run([sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy", str(script)],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.strip().endswith("ok")


def test_a_lightning_fit_with_foreach_nesterov_sgd_records_the_gradient_as_formed(tmp_path, monkeypatch):
    L = pytest.importorskip("lightning.pytorch")
    from tensorquill.lightning import TensorQuillCallback

    class Module(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.net = _model()
            self.formed = []

        def training_step(self, batch, batch_idx):
            return self.net(batch).pow(2).mean()

        def on_before_optimizer_step(self, optimizer):
            self.formed.append({f"net.{n}": p.grad.norm().item() for n, p in self.net.named_parameters()})

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), **SGD)

        def train_dataloader(self):
            torch.manual_seed(0)
            return torch.utils.data.DataLoader(torch.randn(32, 4), batch_size=8)

    monkeypatch.chdir(tmp_path)
    sink = tensorquill.MemorySink()
    module = Module()
    trainer = L.Trainer(default_root_dir=tmp_path, max_steps=3, enable_checkpointing=False, enable_progress_bar=False,
                        enable_model_summary=False, accelerator="cpu", devices=1, logger=False,
                        callbacks=[TensorQuillCallback(sink=sink, weights=False, layers=())])
    trainer.fit(module)
    assert len(module.formed) == 3
    _same([r["grad_norms"] for r in sink.records], module.formed)
