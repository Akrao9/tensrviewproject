"""Round 3 of the scalars lock's first tip (lane H2): a test for each part of it the review of f4a31512 found no test
notices, each failing with that part taken out, and the fork handler's. Run on PyTorch 2.15.0 and 2.6.0 CPU, Python
3.12, on an Apple M1 Pro, Dec 5, 2026.
"""

from __future__ import annotations

import inspect
import os
import select
import signal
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

WAIT = 10.0


def _open(every: int = 4, **options):
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    session = tensorquill.init(model, sink=MemorySink(), run_id="r3", layers=(), grads=False, weights=False,
                               heartbeat_seconds=None, stack_seconds=None, every=every, **options)
    return session, model, torch.optim.SGD(model.parameters(), lr=0.01)


def _step(model, opt) -> None:
    model(torch.ones(2, 4)).sum().backward()
    opt.step()
    opt.zero_grad()


def _by_step(session) -> dict[int, dict]:
    return {r["step"]: r.get("scalars", {}) for r in session._sink.records if r.get("seq") is None}


def _run(target, name: str):
    errors: list[BaseException] = []
    done = threading.Event()

    def body():
        try:
            target()
        except BaseException as error:  # noqa: BLE001
            errors.append(error)
        finally:
            done.set()

    thread = threading.Thread(target=body, name=name, daemon=True)
    thread.start()
    return thread, errors, done


def _at_line(function, text: str, action):
    """A trace function that runs `action` once on the thread that reaches the first line of `function` whose text is
    `text`, as a signal handler would run there."""
    function = inspect.unwrap(function)
    code = function.__code__
    source, first = inspect.getsourcelines(function)
    line = first + next(i for i, t in enumerate(source) if t.strip() == text)
    fired = [False]

    def local(frame, event, arg):
        if event == "line" and frame.f_lineno == line and not fired[0]:
            fired[0] = True
            action()
        return local

    return (lambda frame, event, arg: local if frame.f_code is code else None), fired


def _held_by_another_thread(session):
    """Another thread takes the scalars lock and holds it until the returned event is set."""
    taken, let_go = threading.Event(), threading.Event()

    def hold():
        with session._scalars_lock:
            taken.set()
            let_go.wait(WAIT)

    holder, _, _ = _run(hold, "holder")
    assert taken.wait(WAIT)
    return holder, let_go


def test_a_handler_that_logs_under_eval_inside_its_own_threads_hand_over_goes_on():
    """A handler on the training thread that logs under "eval" while that thread is handing the ring over: its own
    hand-over's mark is not another thread's (_handed_over_elsewhere), so the log does not wait for it. Taken out, the
    log gave the lock back, found nothing to wait for, took it again and looped for good."""
    session, model, opt = _open()
    _step(model, opt)
    _step(model, opt)
    session.set_phase("eval")
    tracer, fired = _at_line(capture.Session._flush_ring, "n = len(self._steps)",
                             lambda: session.log({"from_handler": 1.0}))

    def flush():
        sys.settrace(tracer)
        try:
            session.flush()
        finally:
            sys.settrace(None)

    trainer, errors, done = _run(flush, "train")
    assert done.wait(5), "the handler's log waited for its own thread's hand-over"
    assert fired[0] and not errors, errors
    session.set_phase("train")
    session.close()
    assert _by_step(session)[1]["from_handler"] == 1.0


def test_adding_to_the_newest_step_waits_for_the_lock():
    """_add_to_newest (an optimizer that steps after the lead adds its loss to the newest step) replaces the newest
    row under the scalars lock, as a log under "eval" on another thread does: while another thread holds the lock it
    waits. Without the lock it went on at once."""
    session, model, opt = _open()
    _step(model, opt)
    holder, let_go = _held_by_another_thread(session)
    adder, errors, done = _run(lambda: session._add_to_newest("loss", torch.tensor(2.0)), "adder")
    waited = not done.wait(0.3)
    let_go.set()
    assert done.wait(WAIT) and not errors, errors
    holder.join(WAIT)
    session.close()
    assert waited, "_add_to_newest replaced the newest row while another thread held the lock"


def test_taking_a_step_back_waits_for_the_lock():
    """A step's take-back (_take_back_step: a signal's exception cut the step's end short) resets the pending values and
    the step count under the scalars lock, as a step's end moves them: while another thread holds the lock it waits.
    Without the lock it went on at once."""
    session, model, opt = _open()
    _step(model, opt)
    holder, let_go = _held_by_another_thread(session)
    backer, errors, done = _run(session._take_back_step, "back")
    waited = not done.wait(0.3)
    let_go.set()
    assert done.wait(WAIT) and not errors, errors
    holder.join(WAIT)
    session.close()
    assert waited, "the take-back reset the pending values while another thread held the lock"


def test_a_wait_for_another_threads_hand_over_does_not_wait_for_this_threads_own(monkeypatch):
    """A log under "eval" on a thread that has a hand-over of its own under way (a handler) waits only for the other
    thread's hand-over: when that one ends, it goes on. Waiting for its own as well, it waited the whole bound
    (SCALARS_FLUSH_SECONDS, 3 s here)."""
    monkeypatch.setattr(capture, "SCALARS_FLUSH_SECONDS", 3.0)
    session, model, opt = _open()
    _step(model, opt)
    me = threading.get_ident()
    session._freezers[me] = 1  # this thread's own hand-over
    session._freezers[-1] = 1  # another thread's
    session.set_phase("eval")

    def end_the_other():
        time.sleep(0.2)
        with session._freeze_lock:
            session._freezers.pop(-1, None)
            session._thawed.notify_all()

    other, _, _ = _run(end_the_other, "other")
    began = time.monotonic()
    session.log({"v": 1.0})
    took = time.monotonic() - began
    other.join(WAIT)
    session._freezers.pop(me, None)
    session.set_phase("train")
    session.close()
    assert took < 1.5, took


def test_an_eager_log_after_a_compiled_late_log_of_the_same_name_keeps_the_eager_value():
    """Under "eval" a compiled function's value is kept apart (_late_traced) and put on the newest step later. An
    eager log of the same name after it first puts it there and then writes its own, so the later, eager value is
    the one recorded. Without that, the next flush put the compiled function's earlier value over it."""
    session, model, opt = _open()
    _step(model, opt)
    torch._dynamo.reset()
    try:
        with session.phase("eval"):
            torch.compile(lambda x: session.log({"eval/x": x}), backend="eager", fullgraph=True)(1.0)
            session.log({"eval/x": 2.0})
        session.close()
    finally:
        torch._dynamo.reset()
    assert _by_step(session)[0]["eval/x"] == 2.0


def test_a_handler_that_logs_under_eval_while_the_ring_is_refilled_raises_nothing():
    """A full ring keeps its newest step back (_hold_newest): the ring's lists are emptied and refilled one by one, so
    for a moment a step is in memory with no scalars row. A handler that logs under "eval" right then finds no newest
    row and its value is left out with the one warning; nothing is raised. Reading the newest row without checking the
    row list raised IndexError into training there."""
    session, model, opt = _open(every=2)
    _step(model, opt)
    tracer, fired = _at_line(capture.Session._hold_newest,
                             'self._ring_scalars, self._ring_amp = block["scalars"][-1:], block["amps"][-1:]  # on the CPU now',
                             lambda: (session.set_phase("eval"), session.log({"from_handler": 1.0}),
                                      session.set_phase("train")))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sys.settrace(tracer)
        try:
            _step(model, opt)  # the ring fills: the newest step is kept back
        finally:
            sys.settrace(None)
        stopped = session._stopped  # an error inside the hand-over stops capture
        session.close()
    assert fired[0] and not stopped
    assert [w for w in caught if "'from_handler'" in str(w.message)]


def test_a_handler_that_logs_at_the_entry_of_the_step_ends_give_raises_nothing(monkeypatch):
    """A signal handler that logs runs on the training thread at the entry of the step end's give-back. With a count
    kept by each section (round 3's first form) its own section healed the lock as one left behind, and the step's end
    then gave back a lock it no longer held: that RuntimeError is passed over; raised, it went into training from the
    optimizer's step. Since the frames are looked at instead (`Session._section_holds`), the step's end is seen
    holding the lock and the handler takes it again; nothing is raised either way."""
    session, model, opt = _open()
    _step(model, opt)
    real = capture.Session._give
    armed = [True]

    def give(self):
        if armed[0] and sys._getframe(1).f_code.co_name == "_commit":
            armed[0] = False
            session.log({"from_handler": 1.0})  # what a handler run at _give's entry does
        return real(self)

    monkeypatch.setattr(capture.Session, "_give", give)
    _step(model, opt)
    monkeypatch.setattr(capture.Session, "_give", real)
    assert not armed[0]
    _step(model, opt)
    session.close()
    assert not session._scalars_lock._is_owned()


def test_a_handler_that_logs_inside_a_locked_section_leaves_the_section_its_lock():
    """A signal handler that logs while the training thread is inside session.log's locked section, the lock taken:
    its take finds the lock its thread's own, sees the section's frame holding it (`Session._section_holds`) and takes
    it again, so the section still holds the lock when the handler returns, and both values are on the step. Fails
    with `_section_holds` answering False (the handler then gives the section's lock back as one left behind)."""
    session, model, opt = _open()
    _step(model, opt)
    owned = []

    def handler():
        session.log({"from_handler": 1.0})
        owned.append(session._scalars_lock._is_owned())

    tracer, fired = _at_line(capture.Session._write_scalars,
                             'where, row = ("pending", self._steps_committed), self._pending_scalars', handler)
    try:
        sys.settrace(tracer)
        session.log({"mine": 2.0})
    finally:
        sys.settrace(None)
    assert fired[0] and owned == [True]
    assert not session._scalars_lock._is_owned()
    _step(model, opt)
    session.close()
    record = _by_step(session)[1]
    assert record["from_handler"] == 1.0 and record["mine"] == 2.0


def test_every_take_of_the_scalars_lock_is_kept_in_a_local_named_locked_in_capture():
    """`Session._section_holds` tells a section holding the lock by its frame: a function of capture.py with a local
    `locked` that is True, or None while the section is taking. So every call of `_take` or `_take_for_newest` on a
    session must be `locked = ...`, every function that makes one outside `_take_for_newest` must start its local at
    None, and no other module may take the lock."""
    import ast
    import pathlib

    takers = {"_take", "_take_for_newest"}
    source = pathlib.Path(capture.__file__)
    for path in sorted(source.parent.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert "_scalars_lock" not in text or path == source, path.name
    tree = ast.parse(source.read_text(encoding="utf-8"))
    session = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Session")
    kept = {id(n.value) for n in ast.walk(session) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
            and [getattr(t, "id", None) for t in n.targets] == ["locked"]}
    calls = [n for n in ast.walk(session) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr in takers and getattr(n.func.value, "id", None) == "self"]
    assert len(calls) >= 8, len(calls)
    assert [n.lineno for n in calls if id(n) not in kept] == []
    for function in (n for n in ast.walk(session) if isinstance(n, ast.FunctionDef) and n.name != "_take_for_newest"):
        if any(id(n.value) in kept for n in ast.walk(function) if isinstance(n, ast.Assign)):
            starts = [n for n in ast.walk(function) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
                      and [getattr(t, "id", None) for t in n.targets] == ["locked"]]
            assert [n.value.value for n in starts] == [None], function.name


def test_a_handler_that_logs_between_a_sections_take_and_its_storing_leaves_the_section_its_lock():
    """A signal handler that logs after session.log's section took the lock and before the section stored that in
    `locked` (here at the return of `_hold_scalars`): the section's local still reads None, "taking", which
    `Session._section_holds` counts as holding, so the handler takes the lock again and the section still owns it
    afterwards. With the local starting at False the handler gave the section's lock back and the section wrote
    without it (an independent review's finding, Dec 5, 2026)."""
    session, model, opt = _open()
    _step(model, opt)
    owned = []

    def handler():
        session.log({"from_handler": 1.0})
        owned.append(session._scalars_lock._is_owned())

    tracer, fired = _at_line(capture.Session._hold_scalars, "return True", handler)
    try:
        sys.settrace(tracer)
        session.log({"mine": 2.0})
    finally:
        sys.settrace(None)
    assert fired[0] and owned == [True]
    assert not session._scalars_lock._is_owned()
    _step(model, opt)
    session.close()
    record = _by_step(session)[1]
    assert record["from_handler"] == 1.0 and record["mine"] == 2.0


def test_a_left_out_warning_cut_short_is_said_by_the_next_value_left_out(monkeypatch):
    """The warning for a value left out is marked said under the lock and given after it. An exception raised into the
    thread while it is given (a signal handler's) marks it unsaid again, so the next value left out says it; kept
    marked, the session said nothing more."""
    session, model, opt = _open()
    said: list[str] = []
    real = capture._warn
    cut = [True]

    def warn(message, stacklevel=2):
        if cut[0] and "left out" in message:
            cut[0] = False
            raise KeyboardInterrupt("while the warning was given")
        said.append(message)
        return real(message, stacklevel)

    monkeypatch.setattr(capture, "_warn", warn)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with session.phase("eval"):
            with pytest.raises(KeyboardInterrupt):
                session.log({"first": 1.0})  # no step in memory: left out
            session.log({"second": 2.0})
        session.close()
    assert [m for m in said if "left out" in m and "'second'" in m]


def test_a_hand_over_inside_a_hand_over_on_one_thread_keeps_its_mark_until_the_outer_ends():
    """A handler that flushes or closes inside its thread's hand-over makes a hand-over of its own: the marks are
    counted, so the inner one's end leaves the thread marked until the outer one ends. A plain mark was cleared by the
    inner end, and a write to the newest row from another thread then landed on a row the outer hand-over had
    already copied."""
    session, model, opt = _open()
    me = threading.get_ident()
    outer, inner = [False], [False]
    session._freeze_scalars(outer)
    session._freeze_scalars(inner)
    session._thaw_scalars()
    still = session._freezers.get(me)
    session._thaw_scalars()
    session.close()
    assert still == 1 and me not in session._freezers


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork here")
def test_a_child_forked_while_another_thread_holds_the_lock_logs_at_once():
    """A process forked while another thread holds a session's lock (as multiprocessing's fork start method does) has a
    copy of the lock taken by a thread that does not exist in it. The locks are made again in the child
    (os.register_at_fork), as logging does for its handlers' locks: the child's logs return at once. At f4a31512 every
    log in the child waited 1 s."""
    session, model, opt = _open()
    _step(model, opt)
    taken, let_go = threading.Event(), threading.Event()

    def hold():
        with session._scalars_lock:
            taken.set()
            let_go.wait(WAIT)

    holder, _, _ = _run(hold, "holder")
    assert taken.wait(WAIT)
    read, write = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Python 3.12: forking a process with threads is deprecated
        pid = os.fork()
    if pid == 0:  # the child
        try:
            began = time.monotonic()
            session.log({"child": 1.0})
            session.log({"child": 2.0})
            os.write(write, f"{time.monotonic() - began:.3f}".encode())
        finally:
            os._exit(0)
    os.close(write)
    try:
        took = float(os.read(read, 64).decode() or "nan")
        os.waitpid(pid, 0)
    finally:
        os.close(read)
        let_go.set()
        holder.join(WAIT)
    session.close()
    assert took < 0.5, took



@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork here")
def test_a_child_forked_while_another_thread_holds_the_hand_over_lock_does_not_hang():
    """A child forked while another thread holds the hand-over's lock (_freeze_lock) has it taken for good: its next
    log under "eval" and its close() waited for it for ever at f4a31512. Made again in the child, both return."""
    session, model, opt = _open()
    _step(model, opt)
    taken, let_go = threading.Event(), threading.Event()

    def hold():
        with session._freeze_lock:
            taken.set()
            let_go.wait(WAIT)

    holder, _, _ = _run(hold, "holder")
    assert taken.wait(WAIT)
    read, write = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pid = os.fork()
    if pid == 0:  # the child
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                session.set_phase("eval")
                session.log({"child": 1.0})
                session.close()
            os.write(write, b"done")
        finally:
            os._exit(0)
    os.close(write)
    try:
        ready, _, _ = select.select([read], [], [], 10.0)
        answer = os.read(read, 16) if ready else b""
        if not ready:
            os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
    finally:
        os.close(read)
        let_go.set()
        holder.join(WAIT)
    session.close()
    assert answer == b"done", "the child hung on the hand-over's lock"


def test_a_users_value_pending_at_close_over_a_mirrored_one_gets_no_mirror_sentence(monkeypatch):
    """A value left out at close() is said to be the mirror's only when the pending value is the very object the mirror
    stored: here the tracker logs "k", the user logs "k" after it on the same step (which replaces it), and with no
    step in memory at close() the warning has no mirror sentence. By name alone it said the user's value came from the
    tracker."""
    from capture_tracker_stand_ins import wandb_stand_in

    stand_in = wandb_stand_in(lambda name, module: monkeypatch.setitem(sys.modules, name, module))
    stand_in.module.init()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session, model, opt = _open(mirror_scalars=True)
        _step(model, opt)
        session.flush()  # no step in memory from here
        stand_in.module.log({"k": 0.9})
        session.log({"k": 0.2})
        session.close()
    said = [str(w.message) for w in caught if "left out" in str(w.message) and "'k'" in str(w.message)]
    assert len(said) == 1 and "mirror_scalars" not in said[0], said


def test_the_mirrors_marks_are_kept_for_two_places_only(monkeypatch):
    """What the mirror stored where (_mirror_marks) is kept for the step in progress and the newest step only: older
    places are dropped as a new one is used, so the marks do not grow with the run."""
    from capture_tracker_stand_ins import wandb_stand_in

    stand_in = wandb_stand_in(lambda name, module: monkeypatch.setitem(sys.modules, name, module))
    stand_in.module.init()
    session, model, opt = _open(mirror_scalars=True)
    for i in range(20):
        stand_in.module.log({"loss": float(i)})
        if i % 2:
            with session.phase("eval"):
                stand_in.module.log({"eval/x": float(i)})
        _step(model, opt)
    kept = len(session._mirror_marks)
    session.close()
    assert kept <= 2, kept


def test_an_integer_a_compiled_function_logs_is_not_judged_while_traced():
    """An integer logged inside a compiled function is not checked for its length while traced (the check reads it,
    and Dynamo then specialized the function on its value): a count that changes at every call compiles the
    function at most twice (once, then once with the count dynamic), not at every call."""
    session, model, opt = _open()
    compiled = []

    def backend(gm, inputs):
        compiled.append(gm)
        return gm.forward

    torch._dynamo.reset()
    forward = torch.compile(lambda x, n: (model(x).sum(), session.log({"n": n}))[0], backend=backend)
    try:
        for n in range(1, 8):
            forward(torch.ones(2, 4), n).backward()
            opt.step()
            opt.zero_grad()
        session.close()
    finally:
        torch._dynamo.reset()
    assert len(compiled) <= 2, len(compiled)
    assert [row["n"] for _, row in sorted(_by_step(session).items())] == list(range(1, 8))
