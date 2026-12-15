"""An independent review of round 2's first tip of the scalars lock (2fb75ebc..f4a31512): what its tests do not hold.

Each test fails at f4a31512 (PyTorch 2.15.0 and 2.6.0 CPU); at 2fb75ebc, which has no scalars lock, they skip. The first two stand for a signal handler run at an eval-breaker check: CPython checks for pending signals
after a C call returns and when a Python function starts (its RESUME), so a handler can run right after
`lock.acquire` returned inside `Session._hold_scalars`, before `_take` counts the take, and at the entry of `_give`,
before it counts the give-back. Both were reached with real signals on CPython 3.12 (Apple M1 Pro, Dec 5, 2026):
SIGUSR1 sent to the main thread every 10 us while it logged and stepped, a handler that calls `session.log` made one
of 27,838 handled signals raise `RuntimeError: cannot release un-acquired lock` out of `session.log` (none at
2fb75ebc); a handler that raises KeyboardInterrupt in a frame of capture.py left the lock taken with a count of 1 in
7 of 41 interrupts, and from then on every `session.log` on another thread waited 1 s and wrote without the lock.
Here the handler is called by a stand-in at the same point, so the order is forced.
"""

from __future__ import annotations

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


@pytest.fixture(autouse=True)
def a_scalars_lock():
    if not hasattr(capture.Session, "_give"):
        pytest.skip("no scalars lock at this commit")


def _open(every: int = 4):
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    session = tensorquill.init(model, sink=MemorySink(), run_id="review-r2", layers=(), grads=False, weights=False,
                               heartbeat_seconds=None, stack_seconds=None, every=every, mirror_scalars=False)
    return session, model, torch.optim.SGD(model.parameters(), lr=0.01)


def _step(model, opt) -> None:
    model(torch.ones(2, 4)).sum().backward()
    opt.step()
    opt.zero_grad()


def _by_step(session) -> dict[int, dict]:
    return {r["step"]: r.get("scalars", {}) for r in session._sink.records if r.get("seq") is None}


def test_a_handler_that_logs_right_after_the_step_end_took_the_lock_raises_nothing_into_training(monkeypatch):
    """A signal handler that logs (or closes) runs on the training thread right after the step's end acquired the
    scalars lock and before `_take` counted the take. Its own `_take` finds the lock owned with a count of 0, takes
    it for one left behind and releases it (the heal); the step's end then gives back a lock it no longer holds, and
    RLock.release raises RuntimeError into training from the optimizer's step, which also takes the step back (the
    handler's value with it).

    Smallest fix: `_give` passes over the RuntimeError of a lock the heal has already given back (`try:
    lock.release()` / `except RuntimeError: pass`), with the counting of the next test's fix, under which a handler
    can still heal at `_give`'s entry. Checked in a copy: this file's first two tests and the lane's four thread files
    pass, and 82,751 real signals whose handler logs raised nothing."""
    session, model, opt = _open()
    _step(model, opt)
    real = capture.Session._hold_scalars
    armed = [True]

    def hold(self):
        got = real(self)
        if armed[0] and got and sys._getframe(2).f_code.co_name == "_commit_scalars":
            armed[0] = False
            session.log({"from_handler": 1.0})  # what a handler run at the check after lock.acquire returned does
        return got

    monkeypatch.setattr(capture.Session, "_hold_scalars", hold)
    _step(model, opt)  # RuntimeError: cannot release un-acquired lock, at f4a31512
    assert not armed[0]
    monkeypatch.setattr(capture.Session, "_hold_scalars", real)
    _step(model, opt)
    session.close()
    assert any(row.get("from_handler") == 1.0 for row in _by_step(session).values())


def test_a_keyboard_interrupt_at_the_entry_of_give_leaves_no_lock_taken_past_the_next_step(monkeypatch):
    """KeyboardInterrupt (Ctrl-C, or W&B's run-stop checker's interrupt_main) raised at the entry of `_give` in the
    step's end: the count of takes is still 1 and the lock is still owned. `_take` heals a lock its thread owns only
    when that count is 0, so the lock is never given back: every later `session.log` on another thread waits
    SCALARS_LOCK_SECONDS and writes without the lock, for the rest of the session. The README says such a lock "is
    given back at that thread's next take, the next step's end at the latest".

    Smallest fix: each caller counts its own locked section, `self._lock_depth.n += 1` as the first statement of its
    `try` and `self._lock_depth.n -= 1` as the first of its `finally` (no call in between, so no check for signals;
    `_lock_depth` a threading.local subclass with `n = 0`); `_take` heals when that count is at most 1 and counts
    nothing; `_give` only releases (with the previous test's fix). Checked in a copy: both tests pass, the lane's four
    thread files pass, and 120 s of real KeyboardInterrupts raised in capture.py's frames left no lock taken.

    Since Dec 5, 2026 nothing is counted: on Python 3.10 an interrupt could cut the count's own update. `_take` looks
    at its thread's frames instead (`Session._section_holds`); this test holds the same behaviour."""
    session, model, opt = _open()
    _step(model, opt)
    real = capture.Session._give
    armed = [True]

    def give(self):
        if armed[0] and sys._getframe(1).f_code.co_name == "_commit_scalars":
            armed[0] = False
            raise KeyboardInterrupt("at _give's entry, as a signal handler raises it there")
        return real(self)

    monkeypatch.setattr(capture.Session, "_give", give)
    with pytest.raises(KeyboardInterrupt):
        _step(model, opt)
    monkeypatch.setattr(capture.Session, "_give", real)
    _step(model, opt)  # the main thread's next take: the README's "next step's end at the latest"
    took: list[float] = []
    errors: list[BaseException] = []

    def other():
        try:
            start = time.monotonic()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                session.log({"other": 1.0})
            took.append(time.monotonic() - start)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    thread = threading.Thread(target=other, name="other")
    thread.start()
    thread.join(10)
    owned = session._scalars_lock._is_owned()
    session.close()
    assert not errors
    assert not owned, "the main thread still holds the scalars lock"
    assert took and took[0] < 0.5, took



def test_a_handler_that_closes_inside_a_hand_over_mark_does_not_hang_the_training_thread():
    """A signal handler that closes the session (a SIGTERM handler's usual work) or logs under "eval" runs on the
    training thread while that thread holds the hand-over's plain lock, inside `_freeze_scalars`' `with
    self._freeze_lock` (a check for signals follows each C call there: threading.get_ident, dict.get). close()
    reaches `_take_for_newest`, whose `_handed_over_elsewhere` takes the same plain lock again: the training thread
    waits for itself, for good. The same holds inside `_thaw_scalars` (eval log, close and flush), forced here too.
    Not reached with real signals in 107,339 steps (SIGUSR1 every 20 us, a handler that logs under "eval"); forced
    here by a stand-in at the line the handler would run before.

    Smallest fix: make `_freeze_lock` a re-entrant lock (`threading.RLock`; `Condition` accepts one), so a handler
    on the thread that holds it reads the marks and goes on. Checked in a copy: this test and the lane's three thread
    files pass."""
    import linecache

    session, model, opt = _open()
    for _ in range(2):
        _step(model, opt)
    state: dict[str, object] = {}

    def body():
        fired = [False]

        def tracer(frame, event, arg):
            if event == "call":
                return tracer if frame.f_code.co_name == "_freeze_scalars" else None
            if (event == "line" and not fired[0]
                    and "frozen[0] = True" in linecache.getline(frame.f_code.co_filename, frame.f_lineno)):
                fired[0] = True
                sys.settrace(None)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    session.close()  # what the handler does
            return tracer

        sys.settrace(tracer)
        try:
            session.flush()  # a hand-over: _freeze_scalars, the copy, _thaw_scalars
            state["fired"] = fired[0]
        except BaseException as e:  # noqa: BLE001
            state["error"] = e
        finally:
            sys.settrace(None)

    thread = threading.Thread(target=body, name="training", daemon=True)
    thread.start()
    thread.join(5)
    hung = thread.is_alive()
    if hung:  # let it go: a plain Lock can be released by any thread
        session._freeze_lock.release()
        thread.join(10)
    assert not hung, "the training thread waited for the hand-over's lock it held itself"
    assert state.get("fired") and "error" not in state, state
