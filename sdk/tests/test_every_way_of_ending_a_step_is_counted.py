"""Every way of ending a step goes through one count of step ends, on a healthy session, a stopped one, a closed one,
one whose step end raised, and one whose step end was taken back by a `flush()` entered inside it (as from a signal
handler) at a probe step.

On a model sharded across ranks the probe's steps follow from that count alone (`Session._cadence_probe`), so a way
of ending a step that does not pass through it puts one rank's probe out of step with its peers'. Each case here is
one process with no sharding: the session is told it coordinates its probe across ranks (`_probe_ranks`), so the
count decides its probe steps as it does on such a model, and the probe callable counts the passes it is entered.
The two-rank runs of `test_fsdp_probe_guard.py` and `test_probe_on_a_model_sharded_across_ranks.py` hold the same
on real ranks.
"""

from __future__ import annotations

import gc
import os
import signal
import time
import warnings
import weakref

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture, capture_step
from tensorquill.sink import MemorySink

STEPS, PROBE_EVERY, STOP_AT = 8, 4, 3
WAYS = ["lead", "two", "ends_step", "closure", "scaler", "manual", "record"]


def _train(way: str, state: str, monkeypatch: pytest.MonkeyPatch) -> tuple[int, int]:
    """Train STEPS steps ended `way`, with the session `state` from step STOP_AT on; the count of step ends and
    the probe's passes."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    params = list(model.parameters())
    optimizers = ([torch.optim.SGD(params[:2], lr=0.01), torch.optim.SGD(params[2:], lr=0.01)]
                  if way in ("two", "ends_step") else [torch.optim.SGD(params, lr=0.01)])
    scaler = torch.amp.GradScaler("cpu", init_scale=1.0) if way == "scaler" else None
    fixed = torch.randn(2, 4)
    passes = []

    def probe(m: nn.Module) -> torch.Tensor:
        passes.append(1)
        return m(fixed)

    if state == "raised":
        commit = capture_step._StepAccount.commit

        def raising(self, step, *more, **kwargs):
            if self.session._next_step == STOP_AT:
                raise RuntimeError("planted: the step end raises")
            return commit(self, step, *more, **kwargs)

        monkeypatch.setattr(capture_step._StepAccount, "commit", raising)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(
            model, sink=MemorySink(), every=2, probe=probe, probe_every=PROBE_EVERY, heartbeat_seconds=None,
            stack_seconds=None, auto_step=way not in ("manual", "record"),
            **({"scaler": scaler} if scaler is not None else {}),
            **({"ends_step": optimizers[1]} if way == "ends_step" else {}),
        )
        session._probe_ranks = True
        if state == "taken-back":
            scalars = session._commit_scalars

            def flushing() -> None:
                scalars()
                if session._next_step == STOP_AT + 1:
                    session.flush()  # as a signal handler's flush() inside the step end takes the step back

            session._commit_scalars = flushing
        for step in range(STEPS):
            if step == STOP_AT and state == "stopped":
                session.stop(RuntimeError("planted: the loop's own code raised"))
            if step == STOP_AT and state == "closed":
                session.close()
            x, y = torch.randn(8, 4), torch.randn(8, 2)

            def closure() -> torch.Tensor:
                for optimizer in optimizers:
                    optimizer.zero_grad()
                loss = ((model(x) - y) ** 2).mean()
                loss.backward()
                return loss

            if way == "closure":
                optimizers[0].step(closure)
            else:
                loss = closure()
                if scaler is not None:
                    scaler.scale(loss)
                for optimizer in optimizers:
                    scaler.step(optimizer) if scaler is not None else optimizer.step()
                if scaler is not None:
                    scaler.update()
            if way == "manual":
                session.step()
            elif way == "record":
                session.record_step(loss=loss.detach())
        ends = session._step_ends
        session.close()
        capture._retire_counting_sessions(model)
    return ends, len(passes)


@pytest.mark.parametrize("state", ["healthy", "stopped", "raised", "closed", "taken-back"])
@pytest.mark.parametrize("way", WAYS)
def test_every_step_end_is_counted_once_and_the_probe_passes_at_the_same_steps(
    way: str, state: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ends, passes = _train(way, state, monkeypatch)
    assert (ends, passes) == (STEPS, STEPS // PROBE_EVERY)


def test_a_new_session_on_the_same_model_takes_over_a_closed_sessions_count() -> None:
    """A closed session whose probe runs on every rank keeps its optimizer hooks to go on counting; a new session on
    the same model takes them off, so only the new one counts from then on."""
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    options = dict(sink=MemorySink(), every=2, heartbeat_seconds=None, stack_seconds=None)

    def step() -> None:
        model(torch.randn(3, 4)).sum().backward()
        optimizer.step()
        optimizer.zero_grad()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = tensorquill.init(model, **options)
        first._probe_ranks = True
        step()
        first.close()
        step()
        assert first._step_ends == 2
        second = tensorquill.init(model, **{**options, "sink": MemorySink()})
        step()
        second.close()
    assert (first._step_ends, second._step_ends) == (2, 1)
    assert first not in capture._counting_after_close


def test_a_closed_session_does_not_keep_its_model_alive_and_its_hooks_go_with_the_model() -> None:
    """A run that makes its model again, three times, and closes the session on each before it goes on: each closed
    session counts while its model lives, but holds it weakly, so once the run lets a model go it is collected, and
    the session's optimizer hooks come off and the session is let go with it."""
    from torch.optim.optimizer import _global_optimizer_post_hooks, _global_optimizer_pre_hooks

    hooks = len(_global_optimizer_pre_hooks) + len(_global_optimizer_post_hooks)

    def one_model() -> weakref.ref:
        model = nn.Linear(4, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        session = tensorquill.init(model, sink=MemorySink(), every=2, probe=lambda m: m(torch.ones(1, 4)),
                                   probe_every=2, heartbeat_seconds=None, stack_seconds=None)
        session._probe_ranks = True
        for _ in range(3):
            model(torch.randn(3, 4)).sum().backward()
            optimizer.step()
            optimizer.zero_grad()
        session.close()
        model(torch.randn(3, 4)).sum().backward()
        optimizer.step()
        assert session._step_ends == 4
        return weakref.ref(model)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        models = [one_model() for _ in range(3)]
    gc.collect()
    assert [m() for m in models] == [None, None, None]
    assert len(_global_optimizer_pre_hooks) + len(_global_optimizer_post_hooks) == hooks
    assert not capture._counting_after_close


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_close_in_a_forked_child_takes_the_childs_hooks_off_at_once() -> None:
    """A child forked from a process whose session's probe runs on every rank closes the session it inherited: the
    child's optimizer hooks come off at once and it holds nothing to go on counting, since a fork is no rank of the
    job; the parent's session goes on counting."""
    from torch.optim.optimizer import _global_optimizer_post_hooks, _global_optimizer_pre_hooks

    def hooks() -> int:
        return len(_global_optimizer_pre_hooks) + len(_global_optimizer_post_hooks)

    before = hooks()
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    def step() -> None:
        model(torch.randn(3, 4)).sum().backward()
        optimizer.step()
        optimizer.zero_grad()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, sink=MemorySink(), every=2, heartbeat_seconds=None, stack_seconds=None)
        session._probe_ranks = True
        step()
        pid = os.fork()
    if pid == 0:
        code = 1
        try:
            session.close()
            optimizer.step()  # no backward: autograd's threads are not usable in a forked child
            code = 0 if (hooks(), session._step_ends, session in capture._counting_after_close) == (before, 1, False) else 2
        finally:
            os._exit(code)
    deadline = time.monotonic() + 30
    while True:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            break
        if time.monotonic() > deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            raise AssertionError("the child did not end")
        time.sleep(0.05)
    assert os.waitstatus_to_exitcode(status) == 0
    step()
    assert session._step_ends == 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session.close()
    capture._retire_counting_sessions(model)
    assert hooks() == before
