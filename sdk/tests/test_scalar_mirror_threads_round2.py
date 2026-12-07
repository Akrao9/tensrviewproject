"""Round 2 of the scalars lock (lane H2), after the review of 1d26b860: the tests its five did not cover.

Built apart from test_scalar_mirror_threads.py's dictionary seam: a training thread is paused at a named line of
capture.py by a trace function, and another thread acts while it waits. Run on PyTorch 2.15.0 and 2.6.0 (CPU),
Python 3.12, on an Apple M1 Pro, Dec 5, 2026.
"""

from __future__ import annotations

import contextlib
import inspect
import os
import sys
import threading
import time
import warnings

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture
from tensorquill.sink import MemorySink

from capture_tracker_stand_ins import wandb_stand_in

WAIT = 10.0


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


def _open(every: int = 4, run_id: str = "round2", **options):
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    session = tensorquill.init(model, sink=MemorySink(), run_id=run_id, layers=(), grads=False, weights=False,
                               heartbeat_seconds=None, stack_seconds=None, every=every, mirror_scalars=True, **options)
    return session, model, torch.optim.SGD(model.parameters(), lr=0.01)


def _step(model, opt) -> None:
    model(torch.ones(2, 4)).sum().backward()
    opt.step()
    opt.zero_grad()


def _by_step(session) -> dict[int, dict]:
    return {r["step"]: r.get("scalars", {}) for r in session._sink.records if r.get("seq") is None}


def _run(target, name: str):
    errors: list[BaseException] = []

    def body():
        try:
            target()
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    thread = threading.Thread(target=body, name=name, daemon=True)
    thread.start()
    return thread, errors


def _joined(*threads: threading.Thread) -> None:
    for thread in threads:
        thread.join(WAIT)
    assert not any(t.is_alive() for t in threads), [t.name for t in threads if t.is_alive()]


@contextlib.contextmanager
def _paused_at(function, text: str):
    """Pause the thread that runs `function` (of capture.py) when it reaches the first line whose text is `text`, until
    the test sets the yielded `go` event; `there` is set when it waits there. A trace function, as a signal handler's
    exception is placed in test_capture_interrupted_step.py, here holding the thread instead of raising."""
    function = inspect.unwrap(function)
    code = function.__code__
    source, first = inspect.getsourcelines(function)
    line = first + next(i for i, t in enumerate(source) if t.strip() == text)
    there, go = threading.Event(), threading.Event()

    def local(frame, event, arg):
        if event == "line" and frame.f_lineno == line and not there.is_set():
            there.set()
            go.wait(WAIT)
        return local

    def tracer(frame, event, arg):
        return local if frame.f_code is code else None

    previous = threading.gettrace() if hasattr(threading, "gettrace") else None
    threading.settrace(tracer)
    try:
        yield there, go
    finally:
        go.set()
        threading.settrace(previous)


# ---- the lock: a thread that logs eagerly while another compiles ---------------------------------------------------


def test_an_eager_log_on_another_thread_while_the_training_thread_compiles_is_written_at_once():
    """PyTorch 2.15 holds torch.compiler.is_compiling() True on every thread for the whole of a compilation, so a
    session.log on another thread then took the traced branch (on 1d26b860 its value went to the traced buffer and
    reached the step's row only at the step's end). The eager branch is chosen with
    torch.compiler.is_dynamo_compiling(), which only Dynamo's tracing reads as True: the value is in the step's row
    as the call returns. (On 2.6.0 the flag was not held, and this passed there.)"""
    session, model, opt = _open()
    _step(model, opt)
    seen = []

    def backend(gm, inputs):  # inside the compilation, on the training thread
        thread, errors = _run(lambda: (session.log({"u": 1.0}), seen.append(dict(session._pending_scalars))), "user")
        _joined(thread)
        assert not errors
        return gm.forward

    torch._dynamo.reset()
    try:
        torch.compile(lambda x: model(x).sum(), backend=backend)(torch.ones(2, 4)).backward()
    finally:
        torch._dynamo.reset()
    assert seen and seen[0].get("u") == 1.0, seen
    opt.step()
    session.close()
    assert _by_step(session)[1]["u"] == 1.0


# ---- the lock: left taken by its owner ----------------------------------------------------------------------------


def test_a_lock_left_taken_by_the_main_thread_is_given_back_at_its_next_take(monkeypatch):
    """The lock can only be left taken by the thread signal handlers run on: an exception raised between its taking
    and the `try` that gives it back. Here the main thread takes it and leaves it (as such an exception would). At its
    next take of its own (its next step's end) it finds the lock its own with no take of its own under way and gives
    it back first: another thread's log then returns at once, under the lock, and explicit wins again. On 1d26b860
    the next take only nested (re-entrant), the lock stayed taken for good, every other thread's take waited 1 s,
    and the session wrote without the lock for the rest of the run."""
    monkeypatch.setattr(capture, "SCALARS_LOCK_SECONDS", 2.0)
    session, model, opt = _open()
    _step(model, opt)
    session._scalars_lock.acquire()  # left taken by the main thread
    _step(model, opt)  # the main thread's next take
    took = []
    thread, errors = _run(lambda: (took.append(time.monotonic()), session.log({"v": 1.0}),
                                   took.append(time.monotonic())), "other")
    _joined(thread)
    assert not errors
    assert took[1] - took[0] < 1.0, took
    assert not session._scalars_lock._is_owned()
    assert not getattr(session, "_scalars_lock_lost", False)
    _step(model, opt)
    session.close()
    assert _by_step(session)[2]["v"] == 1.0


def test_keyboard_interrupts_from_another_thread_never_leave_the_lock_taken(monkeypatch):
    """W&B's run-stop checker stops a run from the W&B side with _thread.interrupt_main(): KeyboardInterrupt in the main
    thread wherever it is, also inside session.log or a step's end. Here each of 60 rounds sends one from a trace
    function at the n-th line run in capture.py's frames (n changing with the round, so the interrupts land all over
    the logging and step-ending code), while the main thread logs and steps; after each, the next step ends and
    another thread logs: the lock is never found taken by the main thread past that step, and the other thread never
    waits for it. The interrupt is sent from the code it lands in, so where it lands does not depend on timing (the
    first form used a timer, and under load one of 60 did not land within the round)."""
    import _thread
    from pathlib import Path

    monkeypatch.setattr(capture, "SCALARS_LOCK_SECONDS", 2.0)
    session, model, opt = _open(every=8)
    _step(model, opt)
    # capture.py and the modules divided from it on Dec 6, 2026 (capture_stats.py and the others): the same lines as before.
    here = {str(path) for path in Path(capture.__file__).parent.glob("capture*.py")}
    slow = []
    landed = 0
    for round_ in range(60):
        nth = 1 + (round_ * 37) % 400
        count = [0]

        def local(frame, event, arg, count=count, nth=nth):
            if event == "line":
                count[0] += 1
                if count[0] == nth:
                    _thread.interrupt_main()
            return local

        def tracer(frame, event, arg, count=count, nth=nth):
            return local if frame.f_code.co_filename in here and count[0] < nth else None

        try:
            sys.settrace(tracer)
            for i in range(2000):
                session.log({"loss": float(i)})
                if i % 50 == 0:
                    _step(model, opt)
            time.sleep(0.05)  # an interrupt still pending is delivered here
        except KeyboardInterrupt:
            landed += 1
        finally:
            sys.settrace(None)
        _step(model, opt)  # the main thread's next take gives back what it left
        took = []
        thread, errors = _run(lambda: (took.append(time.monotonic()), session.log({"other": 1.0}),
                                       took.append(time.monotonic())), "other")
        _joined(thread)
        assert not errors
        assert not session._scalars_lock._is_owned(), round_
        if took[1] - took[0] > 1.0:
            slow.append((round_, took[1] - took[0]))
    assert landed == 60 and slow == [], (landed, slow)
    session.close()


# ---- forced orders across a flush and across close() --------------------------------------------------------------


@pytest.mark.parametrize("pinned", [False, True], ids=["blocking", "pinned"])
@pytest.mark.parametrize("where", ["before_the_copy", "after_the_copy"])
def test_a_late_log_while_the_training_thread_is_paused_inside_a_flush(monkeypatch, pinned, where):
    """The training thread flushes under "eval" and is held inside the hand-over (before or after it copies the newest
    step's row); another thread logs under "eval" meanwhile. The value is on the newest step's record once, or, as
    the flush leaves no step in memory, left out with the one warning; never lost unsaid, nothing raised, and the
    logging thread finishes within the bounds."""
    if pinned:
        from test_pinned_flush import FakeCopies

        monkeypatch.setattr(capture, "_pinned_backend", lambda device: FakeCopies("eager"))
    flush_ring = capture.Session._flush_ring_pinned if pinned else capture.Session._flush_ring
    text = {("before_the_copy", False): "scalars = _scalars_to_cpu(self._ring_scalars)",
            ("after_the_copy", False): "probes = self._ring_probe",
            ("before_the_copy", True): "scalars = _scalars_gather(scalar_rows, moves)",
            ("after_the_copy", True): "checkpoints = _checkpoints_gather(checkpoint_rows, moves)"}[(where, pinned)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session, model, opt = _open(pinned_flush=pinned)
        _step(model, opt)
        _step(model, opt)
        session.set_phase("eval")
        with _paused_at(flush_ring, text) as (there, go):
            trainer, train_errors = _run(session.flush, "train")
            assert there.wait(WAIT)
            user, user_errors = _run(lambda: session.log({"late": 0.5}), "user")
            user.join(0.3)
            go.set()
            _joined(trainer, user)
        assert not train_errors and not user_errors, (train_errors, user_errors)
        session.set_phase("train")
        session.close()
    holding = [step for step, row in _by_step(session).items() if "late" in row]
    said = [str(w.message) for w in caught if "left out" in str(w.message) and "'late'" in str(w.message)]
    assert (holding, said) == ([1], []) or (holding == [] and len(said) == 1), (holding, said)


@pytest.mark.parametrize("line", ["self._attach_pending()  # logged after the last step ended: on that step (`log`)",
                                  "self._flush(hold_newest=False)  # the public `flush()` does nothing once closed"],
                         ids=["before_attach", "after_attach"])
def test_a_log_while_close_is_paused(line):
    """close() is held before or after it puts the values logged since the last step on that step; another thread
    logs meanwhile. Before: the value is on the last record. After: it is taken as logged after close(), which
    records and says nothing. Nothing raises on either thread."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session, model, opt = _open()
        _step(model, opt)
        with _paused_at(capture.Session.close, line) as (there, go):
            closer, close_errors = _run(session.close, "closer")
            assert there.wait(WAIT)
            user, user_errors = _run(lambda: session.log({"during": 1.0}), "user")
            user.join(0.3)
            go.set()
            _joined(closer, user)
    assert not close_errors and not user_errors
    holding = [step for step, row in _by_step(session).items() if "during" in row]
    assert holding == [], holding  # close() had marked the session closed before either line: taken as after it
    assert [str(w.message) for w in caught if "'during'" in str(w.message)] == []