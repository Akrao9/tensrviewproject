"""An independent review of the scalars lock (30ff50e8..1d26b860): what the lane's tests do not hold.

Each test here fails at 1d26b860 and names the fault and its fix in its docstring: the first four on PyTorch 2.6.0
and 2.15.0, the fifth on 2.15.0 (it passes on 2.6.0). At 2fb75ebc the first and fifth pass, the second and third
skip (no lock there) and the fourth fails too. Run on an Apple M1 Pro,
Python 3.12, Dec 5, 2026.
"""

from __future__ import annotations

import sys
import threading
import time

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture
from tensorquill.sink import MemorySink

from capture_tracker_stand_ins import wandb_stand_in


@pytest.fixture(autouse=True)
def no_trackers(monkeypatch):
    for name in ("wandb", "mlflow", "mlflow.tracking", "mlflow.tracking.fluent", "wandb.sdk", "wandb.sdk.wandb_run"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    monkeypatch.delenv("TENSORQUILL_ENDPOINT", raising=False)
    yield
    mirror = sys.modules.get("tensorquill.mirror")
    for session in list(getattr(mirror, "_sessions", [])):
        session.close()


def _open(every: int = 4):
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    session = tensorquill.init(model, sink=MemorySink(), run_id="review", layers=(), grads=False, weights=False,
                               heartbeat_seconds=None, stack_seconds=None, every=every, mirror_scalars=True)
    return session, model, torch.optim.SGD(model.parameters(), lr=0.01)


def _step(model, opt) -> None:
    model(torch.ones(2, 4)).sum().backward()
    opt.step()
    opt.zero_grad()


def _by_step(session) -> dict[int, dict]:
    return {r["step"]: r.get("scalars", {}) for r in session._sink.records if r.get("seq") is None}


# A training script's usual shape: the session and the model are module globals that the compiled functions read.
# (Reached through a closure's cells instead, the same sequence raised nothing here.)
_session = _model = None
_arm = [False]


def _backend(gm, inputs):
    def run(*args):
        if _arm[0]:
            _arm[0] = False
            other = threading.Thread(target=lambda: _session.log({"a": 5.0}), name="other", daemon=True)
            other.start()
            other.join(10)
        return gm.forward(*args)
    return run


def _forward_a(x):
    loss = _model(x).sum()
    _session.log({"a": loss * 0 + 1.0})
    return loss


def _forward_b(x):
    loss = _model(x).sum()
    _session.log({"b": loss * 0 + 2.0})
    return loss


def test_a_compiled_function_whose_entry_buffer_another_thread_empties_raises_nothing_into_training():
    """Two compiled functions log in one step ("a", then "b"), so the traced buffer holds "a" when the second starts.
    Another thread's eager session.log between the second's guards and its write empties the buffer (_emptied, on any
    thread): Dynamo's code for the mutated dictionary reads the entry's key again, and KeyError('a') is raised into
    training from the compiled frame, on PyTorch 2.6.0 and 2.15.0. At 2fb75ebc the traced write went to the step's row,
    which no thread empties, and the step kept a = 5.0. With a background thread logging every 0.5 ms and the eager
    backend, 1373 of 13248 steps raised KeyError at 1d26b860 (2.15.0; 1136 of 10399 on 2.6.0) and none at 2fb75ebc.

    Fix: no thread but the one that runs the compiled code removes a key from a dictionary a traced frame mutates
    (drain _traced_pending only at the step's end and in eager writes on the session's training thread; the mirror's
    rule reads its keys, without popping, as explicit ones), or better, no traced dictionary at all: a traced log
    writes in place into a slot tensor of the session, fixed per name, which the step's end reads eagerly."""
    global _session, _model
    _session, _model, opt = _open()
    torch._dynamo.reset()
    forward_a = torch.compile(_forward_a, backend=_backend)
    forward_b = torch.compile(_forward_b, backend=_backend)
    x = torch.ones(2, 4)
    try:
        for _ in range(2):  # each compiled on the buffers it meets in a step
            forward_a(x).backward()
            forward_b(x).backward()
            opt.step()
            opt.zero_grad()
        forward_a(x).backward()
        _arm[0] = True
        forward_b(x).backward()  # KeyError('a') at 1d26b860
        opt.step()
        opt.zero_grad()
        _session.close()
    finally:
        _arm[0] = False
        torch._dynamo.reset()
    assert {k: float(v) for k, v in _by_step(_session)[2].items()} == {"a": 5.0, "b": 2.0}


def test_a_write_that_waited_for_a_hand_over_never_waits_unbounded_for_the_lock(monkeypatch):
    """_wait_thawed waits with Condition.wait, whose taking back of the lock (_acquire_restore) has no bound. A lock left
    taken by the main thread (an exception a signal handler raises right after _hold_scalars took it: the case the
    1 s fallback exists for) while another thread waits there leaves that thread's session.log blocked for good,
    where every other take of the lock is bounded. Here the hand-over is a stand-in mark (-1) and the exception is
    raised by a trace function at the line after the lock was taken.

    Fix: wait for the hand-over with the scalars lock given up through a Condition of its own (over a plain Lock held
    only by _freeze_scalars and _thaw_scalars), then take the scalars lock again through _hold_scalars, bounded."""
    if not hasattr(capture.Session, "_wait_thawed"):
        pytest.skip("no hand-over wait at this tip")
    monkeypatch.setattr(capture, "SCALARS_FLUSH_SECONDS", 1.0)
    session, model, opt = _open(every=50)
    _step(model, opt)
    session._freezers[-1] = 1  # another thread handing the ring over
    session.set_phase("eval")
    done = threading.Event()
    logger = threading.Thread(target=lambda: (session.log({"val": 1.0}), done.set()), name="logger", daemon=True)
    logger.start()
    time.sleep(0.3)  # the logger waits for the hand-over, the lock given up

    class Cut(BaseException):
        pass

    hold = capture.Session._hold_scalars.__code__
    with open(hold.co_filename) as source:  # closed: an unclosed file is a ResourceWarning, an error under -W error
        lines = source.read().splitlines()

    def tracer(frame, event, arg):
        if frame.f_code is not hold:
            return None

        def local(frame, event, arg):
            if event == "line" and lines[frame.f_lineno - 1].strip() == "return True":
                sys.settrace(None)
                frame.f_trace = None
                raise Cut()
            return local
        return local

    sys.settrace(tracer)
    try:
        session._attach_pending()
    except Cut:
        pass
    finally:
        sys.settrace(None)
    left_taken = session._scalars_lock._is_owned()
    try:
        returned = done.wait(SCALARS_WAIT := 6.0)
    finally:
        while session._scalars_lock._is_owned():  # give the lock back so the logger ends
            session._scalars_lock.release()
        logger.join(10)
    assert left_taken
    assert returned, f"session.log on another thread still blocked {SCALARS_WAIT} s after a lock left taken"


def test_a_lock_held_past_the_bound_by_a_live_thread_does_not_end_explicit_wins_for_the_run(monkeypatch):
    """_hold_scalars takes any lock not free within SCALARS_LOCK_SECONDS as lost for the rest of the session. The
    docstring says only a signal's exception leaves it taken, but a live holder past the bound does too: the
    process stopped and resumed (Slurm's suspend, Ctrl-Z; measured: SIGSTOP 2 s then SIGCONT with two threads
    logging made the flag True in 2 of 2 runs, none of 1 run without the stop), a long garbage collection in
    the holder, CPU starvation. From then on the session writes without the lock and the fault the lane fixed comes
    back: here a mirrored value chosen before a user's session.log, and written after it, replaces it.

    Fix: no latch. Heal a lock left taken by its owner (the leak can only be on the thread a signal handler runs on;
    at its next outermost take, a thread that finds the lock already its own with its own depth counter at 0 gives
    it back first), and on a timeout write without the lock for that one call only."""
    if not hasattr(capture.Session, "_hold_scalars"):
        pytest.skip("no scalars lock at this tip")
    from tensorquill import mirror

    monkeypatch.setattr(capture, "SCALARS_LOCK_SECONDS", 0.3)
    stand_in = wandb_stand_in(lambda name, module: monkeypatch.setitem(sys.modules, name, module))
    stand_in.module.init()
    session, model, opt = _open(every=50)
    _step(model, opt)
    # A live thread holds the lock past the bound (a stand-in for one descheduled or stopped), while training steps.
    taken, release = threading.Event(), threading.Event()

    def holder():
        with session._scalars_lock:
            taken.set()
            release.wait(10)

    h = threading.Thread(target=holder, daemon=True)
    h.start()
    assert taken.wait(10)
    _step(model, opt)  # the step's end waits 0.3 s and takes the lock as lost
    release.set()
    h.join(10)
    # Later, the order the lane fixed: the mirror chose to write "k", a user's session.log of "k" comes, the mirror writes.
    chose, go_on = threading.Event(), threading.Event()
    real_take = mirror._take

    def held_take(*args):
        out = real_take(*args)
        if threading.current_thread().name == "mirror":
            chose.set()
            go_on.wait(10)
        return out

    monkeypatch.setattr(mirror, "_take", held_take)
    tracker = threading.Thread(target=stand_in.module.log, args=({"k": 0.9},), name="mirror", daemon=True)
    tracker.start()
    assert chose.wait(10)
    user = threading.Thread(target=lambda: session.log({"k": 0.2}), name="user", daemon=True)
    user.start()
    time.sleep(0.2)
    go_on.set()
    tracker.join(10)
    user.join(10)
    _step(model, opt)
    session.close()
    assert _by_step(session)[2]["k"] == 0.2


def test_a_mirrored_value_logged_while_the_training_thread_compiles_does_not_replace_an_explicit_one(monkeypatch):
    """torch.compiler.is_compiling() reads a process-wide flag that PyTorch 2.15 holds True for the whole of a
    compilation (torch/_dynamo/convert_frame.py, compile_inner: _compile_session_context), on every thread. So while
    the training thread compiles (the first step, a new shape, an eval function, a recompile: seconds to minutes),
    Session.log on any other thread takes its traced branch: a _MirrorCall skips the mirror's rule (take) and goes
    to _traced_pending, which the step's end drains as an explicit value. Here a user's session.log({"k": 0.2}) is
    made first, alone, and the tracker's {"k": 0.9} on another thread during the compile replaces it: 0.9 at
    1d26b860 on 2.15.0; 0.2 at 2fb75ebc (its mirror decided before calling log) and on 2.6.0 (no such flag).

    Fix: decide the traced branch with torch.compiler.is_dynamo_compiling(), which returns False when run and is
    read as True only by Dynamo's tracing (2.6.0 and 2.15.0 alike), and never take it for a _MirrorCall (the
    mirror's wrapper is torch.compiler.disable'd, so its call is always eager)."""
    stand_in = wandb_stand_in(lambda name, module: monkeypatch.setitem(sys.modules, name, module))
    stand_in.module.init()
    session, model, opt = _open()
    _step(model, opt)
    session.log({"k": 0.2})

    def backend(gm, inputs):  # runs inside the compilation, on the training thread
        tracker = threading.Thread(target=stand_in.module.log, args=({"k": 0.9},), name="mirror", daemon=True)
        tracker.start()
        tracker.join(10)
        return gm.forward

    torch._dynamo.reset()
    try:
        forward = torch.compile(lambda x: model(x).sum(), backend=backend)
        forward(torch.ones(2, 4)).backward()
        opt.step()
        opt.zero_grad()
        session.close()
    finally:
        torch._dynamo.reset()
    assert _by_step(session)[1]["k"] == 0.2
