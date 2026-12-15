"""The scalar mirror across threads: an explicitly logged value always wins over a mirrored one.

With `mirror_scalars=True`, the mirror's choice of which values it may write (a key the step holds from
`session.log` is kept) and its write were two operations: `mirror._log_into` read the step's row, then
called `session.log`. A `session.log` of the same key on another thread between the two was overwritten by the
tracker's value (reproduced by the owner on 44375566 with two threads forced to overlap). The tests here force
each interleaving with events at a seam on the step's row (`_Seam`): a thread that touches the row first waits
there until the test lets it go. A thread that cannot reach the seam because the other holds the session's
scalars lock is waited for a bounded time and then passed over: the order of events is set by the events,
never by a sleep.

Which threads call the trackers' wrapped functions in real use (read Dec 5, 2026 in the wandb and mlflow
repositories): W&B's `Run.log` and `wandb.log` run on the thread that calls them. A search of W&B's SDK for calls of
`log` found one, its autologging of API clients, made from the call or coroutine it patched, so on the job's own
thread or event loop; none from a thread W&B starts (network status, sync backup, its asyncio manager, console
redirection). `wandb.watch`'s hooks call the private `Run._log`, which is not wrapped. MLflow's fluent
`log_metric`/`log_metrics` run on the caller's thread too; its system-metrics thread logs through
`BatchMetricsLogger`, whose flush calls `MlflowClient.log_batch`, and Lightning's autolog through
`MlflowAutologgingQueueingClient`, neither of which is wrapped. So the overlap happens only when the job itself
logs from more than one thread (a background evaluation or data thread that calls the tracker while the
training thread calls `session.log` or steps).
"""

from __future__ import annotations

import faulthandler
import itertools
import sys
import threading
import warnings

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill.sink import MemorySink

from capture_tracker_stand_ins import wandb_stand_in

WAIT = 10.0  # a thread that should get somewhere and does not within this fails the test
BLOCKED = 0.3  # how long a thread that may be held behind the other's lock is waited for before going on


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


@pytest.fixture(autouse=True)
def patient_lock(monkeypatch):
    """The tests hold a thread behind another's lock for up to about 0.6 s on purpose: the bound after which a lock
    is taken as lost is raised, so a slow machine does not take it as lost."""
    from tensorquill import capture

    monkeypatch.setattr(capture, "SCALARS_LOCK_SECONDS", 60.0, raising=False)


@pytest.fixture
def wandb_(monkeypatch):
    stand_in = wandb_stand_in(lambda name, module: monkeypatch.setitem(sys.modules, name, module))
    stand_in.module.init()
    return stand_in


def _open(every: int = 4, run_id: str = "threads"):
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    session = tensorquill.init(model, sink=MemorySink(), run_id=run_id, layers=(), grads=False, weights=False,
                               heartbeat_seconds=None, stack_seconds=None, every=every, mirror_scalars=True)
    return session, model, torch.optim.SGD(model.parameters(), lr=0.01)


def _step(model, opt) -> None:
    model(torch.ones(2, 4)).sum().backward()
    opt.step()  # the TensorQuill step ends here (auto_step)
    opt.zero_grad()


def _by_step(session) -> dict[int, dict]:
    return {r["step"]: r.get("scalars", {}) for r in session._sink.records if r.get("seq") is None}


def _join(*threads: threading.Thread, seconds: float = WAIT) -> None:
    for thread in threads:
        thread.join(seconds)
    alive = [t.name for t in threads if t.is_alive()]
    if alive:
        faulthandler.dump_traceback(all_threads=True)
        pytest.fail(f"threads still running after {seconds} s (a deadlock?): {alive}")


class _Seam(dict):
    """A step's row that holds a named thread at its first touch of the row, until the test lets it go.

    Every way the session and the mirror read or write a row goes through one of these methods: `__iter__`
    is overridden so that `{**row}` and `dict(row)` call `keys()` instead of copying the row in C."""

    def __init__(self, row: dict, gates: dict[str, "_Gate"]) -> None:
        super().__init__(row)
        self.gates = gates

    def _touch(self) -> None:
        gate = self.gates.get(threading.current_thread().name)
        if gate is not None:
            gate.hold()

    # A read is held after it has read, so what the thread goes on with is what the row held before the other
    # thread's turn; a write is held before it writes.

    def get(self, *args):
        found = super().get(*args)
        self._touch()
        return found

    def __getitem__(self, key):
        found = super().__getitem__(key)
        self._touch()
        return found

    def __contains__(self, key):
        found = super().__contains__(key)
        self._touch()
        return found

    def keys(self):
        found = list(super().keys())
        self._touch()
        return found

    def __iter__(self):
        found = list(super().__iter__())
        self._touch()
        return iter(found)

    def items(self):
        found = list(super().items())
        self._touch()
        return found

    def update(self, *args, **kwargs):
        self._touch()
        return super().update(*args, **kwargs)

    def __setitem__(self, key, value):
        self._touch()
        return super().__setitem__(key, value)


class _Gate:
    """One thread's seam: `arrived` once it touches the row, held there until `go`; `done` once its call returned."""

    def __init__(self, name: str, call, at: int = 1) -> None:
        self.arrived, self.go, self.done = threading.Event(), threading.Event(), threading.Event()
        self.held = False
        self.at = at  # held at this touch of the row, the first by default
        self.error: list[BaseException] = []

        def run() -> None:
            try:
                call()
            except BaseException as error:  # noqa: BLE001  reported by the test
                self.error.append(error)
            finally:
                self.done.set()

        self.thread = threading.Thread(target=run, name=name, daemon=True)

    def hold(self) -> None:
        if self.held:
            return
        self.at -= 1
        if self.at > 0:
            return
        self.held = True
        self.arrived.set()
        assert self.go.wait(WAIT)

    def reached(self) -> None:
        """Wait for the thread to be at its seam or finished; one held behind the other's lock gets neither."""
        for _ in range(int(BLOCKED / 0.01)):
            if self.arrived.wait(0.01) or self.done.is_set():
                return


ORDERS = [order for order in itertools.permutations(["Ma", "Mb", "Ua", "Ub"])
          if order.index("Ma") < order.index("Mb") and order.index("Ua") < order.index("Ub")]


def _race(session, row_owner, order, mirror_call, user_call) -> None:
    """Run the mirror's call and the user's call on two threads, in `order` of four events: Ma (the mirror's
    thread started, at its seam on the row), Mb (let go, and its call returned), Ua and Ub the same for the user's
    call. `row_owner` puts the seam in place of the row the two will write."""
    gates = {"mirror": _Gate("mirror", mirror_call), "user": _Gate("user", user_call)}
    row_owner(gates)
    for event in order:
        gate = gates["mirror" if event[0] == "M" else "user"]
        if event[1] == "a":
            gate.thread.start()
            gate.reached()
        else:
            gate.go.set()
            gate.done.wait(BLOCKED)  # held behind the other's lock: it finishes once that one is let go
    for gate in gates.values():
        gate.go.set()
    _join(*(gate.thread for gate in gates.values()))
    for gate in gates.values():
        assert not gate.error, gate.error
    assert not getattr(session, "_scalars_lock_lost", False)


def _pending_seam(session):
    def put(gates):
        session._pending_scalars = _Seam(session._pending_scalars, gates)
    return put


def _newest_seam(session):
    def put(gates):
        session._ring_scalars[-1] = _Seam(session._ring_scalars[-1], gates)
    return put


# ---- 1. one user log and one mirrored log of the same key, in every order ------------------------------------------


@pytest.mark.parametrize("order", ORDERS, ids=["-".join(o) for o in ORDERS])
@pytest.mark.parametrize("phase", ["train", "eval"])
@pytest.mark.parametrize("mine,theirs", [(0.2, 0.9), (2, 9)], ids=["float", "int"])
def test_an_explicit_value_wins_over_a_mirrored_one_in_every_order(wandb_, order, phase, mine, theirs):
    """The user logs `mine`, the tracker on another thread logs `theirs` for the same key, on the same step: the
    record holds `mine` whatever the order. "train" writes into the step in progress, "eval" into the newest step
    still in memory (lane AK-5), the integer case through the mirror's `_MirroredInt`. On 2fb75ebc the orders that
    let the user's call finish between the mirror's check and its write (Ma-Ua-Ub-Mb, Ua-Ma-Ub-Mb) recorded
    `theirs`."""
    session, model, opt = _open()
    _step(model, opt)
    _step(model, opt)
    target = 2 if phase == "train" else 1
    mirror_call = lambda: wandb_.module.log({"k": theirs})  # noqa: E731
    user_call = lambda: session.log({"k": mine})  # noqa: E731
    if phase == "train":
        _race(session, _pending_seam(session), order, mirror_call, user_call)
        _step(model, opt)
    else:
        with session.phase("eval"):
            _race(session, _newest_seam(session), order, mirror_call, user_call)
    session.close()
    got = _by_step(session)[target]["k"]
    assert got == mine and type(got) is type(mine), (order, got)
    assert wandb_.values() == [{"k": theirs}]  # the tracker got its own value either way


# ---- 2. one after the other on one thread -----------------------------------------------------------------------


@pytest.mark.parametrize("phase", ["train", "eval"])
def test_the_rule_one_after_the_other(wandb_, phase):
    """Mirror then user: the user's value; user then mirror: the user's stays; mirror then mirror: the later
    mirrored value (as on 2fb75ebc, kept)."""
    session, model, opt = _open()
    _step(model, opt)
    _step(model, opt)

    def calls():
        wandb_.module.log({"a": 0.9})
        session.log({"a": 0.2})
        session.log({"b": 0.2})
        wandb_.module.log({"b": 0.9})
        wandb_.module.log({"c": 0.9})
        wandb_.module.log({"c": 0.8})

    if phase == "train":
        calls()
        _step(model, opt)
        target = 2
    else:
        with session.phase("eval"):
            calls()
        target = 1
    session.close()
    row = _by_step(session)[target]
    assert (row["a"], row["b"], row["c"]) == (0.2, 0.2, 0.8)


# ---- 3. another key; the user's value is never taken for the mirror's ---------------------------------------------


@pytest.mark.parametrize("order", ORDERS, ids=["-".join(o) for o in ORDERS])
@pytest.mark.parametrize("phase", ["train", "eval"])
def test_a_user_log_and_a_mirrored_log_of_another_key_both_land(wandb_, order, phase):
    """Under "eval" a value goes on the newest step by replacing its row with a copy that holds it: on 2fb75ebc the
    copy was made from the row as read before the other thread's write, and one of the two values was lost
    (Ua-Ma-Mb-Ub, Ma-Ua-Mb-Ub and the like)."""
    session, model, opt = _open()
    _step(model, opt)
    _step(model, opt)
    mirror_call = lambda: wandb_.module.log({"m": 0.9})  # noqa: E731
    user_call = lambda: session.log({"u": 0.2})  # noqa: E731
    if phase == "train":
        _race(session, _pending_seam(session), order, mirror_call, user_call)
        _step(model, opt)
        target = 2
    else:
        with session.phase("eval"):
            _race(session, _newest_seam(session), order, mirror_call, user_call)
        target = 1
    session.close()
    row = _by_step(session)[target]
    assert (row.get("m"), row.get("u")) == (0.9, 0.2), order


@pytest.mark.parametrize("phase", ["train", "eval"])
def test_a_value_the_user_logs_right_after_the_mirrors_write_is_never_taken_for_the_mirrors(wandb_, phase):
    """The mirror wrote its value, then read the row again to remember what it had stored: a user's value of the same
    key written between the two was remembered as the mirror's, and the tracker's next value replaced it. Here
    the tracker's call is held right after `session.log` returns on its thread while the user logs 0.2; the tracker's
    next value, 0.8, must not replace it. On 2fb75ebc the record held 0.8."""
    session, model, opt = _open()
    _step(model, opt)
    _step(model, opt)
    own_log = session.log
    wrote, go_on = threading.Event(), threading.Event()

    def held(*args, **kwargs):
        out = own_log(*args, **kwargs)
        if threading.current_thread().name == "tracker":
            wrote.set()
            assert go_on.wait(WAIT)
        return out

    session.log = held

    def race():
        tracker = threading.Thread(target=wandb_.module.log, args=({"k": 0.9},), name="tracker", daemon=True)
        tracker.start()
        try:
            assert wrote.wait(WAIT)
            own_log({"k": 0.2})
        finally:
            go_on.set()
            _join(tracker)
        wandb_.module.log({"k": 0.8})

    if phase == "train":
        race()
        _step(model, opt)
        target = 2
    else:
        with session.phase("eval"):
            race()
        target = 1
    del session.log
    session.close()
    assert _by_step(session)[target]["k"] == 0.2


def test_a_user_value_left_out_beside_a_mirrored_one_gets_no_mirror_sentence(wandb_):
    """Before the first step, under "eval", nothing is in memory: both values are left out, said once. The tracker's
    call is held inside `session.log` (before its row is read) while the user's own value of another key is left
    out first: its warning has no mirror sentence. (This held on 2fb75ebc too, since 8fc97ea3 made the mirror's
    mark the logging thread's own; kept for the change that passes the mark with the call.)"""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session, model, opt = _open()
        own_log = session.log
        inside, go_on = threading.Event(), threading.Event()

        def held(*args, **kwargs):
            if threading.current_thread().name == "tracker":
                inside.set()
                assert go_on.wait(WAIT)
            return own_log(*args, **kwargs)

        session.log = held
        with session.phase("eval"):
            tracker = threading.Thread(target=wandb_.module.log, args=({"m": 0.5},), name="tracker", daemon=True)
            tracker.start()
            try:
                assert inside.wait(WAIT)
                own_log({"u": 1.0})
            finally:
                go_on.set()
                _join(tracker)
        del session.log
        session.close()
    said = [str(w.message) for w in caught if "left out" in str(w.message)]
    assert len(said) == 1 and "'u'" in said[0] and "mirror_scalars" not in said[0], said


# ---- 4. a step ending while other threads log ---------------------------------------------------------------------


def test_steps_ending_while_four_threads_log_put_each_value_on_one_step(wandb_):
    """A training thread steps while two threads log through the tracker and two through `session.log`, 5,000
    values each (20,000 in all), each under a key of its own: every value is on exactly one step's record (none
    lost, none twice), nothing raises on any thread, and the session's scalars lock was never taken as lost. A
    run that does not end within its bound fails with every thread's stack."""
    session, model, opt = _open(every=8, run_id="stress")
    each = 5000
    stop = threading.Event()
    errors: list[BaseException] = []

    def guarded(work):
        def run():
            try:
                work()
            except BaseException as error:  # noqa: BLE001
                errors.append(error)
        return run

    stepped = threading.Condition()
    steps_done = [0]

    def wait_for_a_step(seen: int) -> int:
        """Every 500 values a logging thread waits (at most WAIT) for the training thread to end a step past the one it
        saw last, so steps do end while the values come, on any machine."""
        with stepped:
            stepped.wait_for(lambda: steps_done[0] > seen, WAIT)
            return steps_done[0]

    def mirrored(t):
        def work():
            seen = 0
            for i in range(each):
                wandb_.module.log({f"m{t}/{i}": float(i)})
                if i % 500 == 499:
                    seen = wait_for_a_step(seen)
        return work

    def logged(t):
        def work():
            seen = 0
            for i in range(each):
                session.log({f"u{t}/{i}": float(i)})
                if i % 500 == 499:
                    seen = wait_for_a_step(seen)
        return work

    def train():
        x = torch.ones(2, 4)
        while not stop.is_set():
            model(x).sum().backward()
            opt.step()
            opt.zero_grad()
            with stepped:
                steps_done[0] += 1
                stepped.notify_all()

    loggers = [threading.Thread(target=guarded(f(t)), name=f"log-{f.__name__}-{t}", daemon=True)
               for f in (mirrored, logged) for t in (0, 1)]
    trainer = threading.Thread(target=guarded(train), name="train", daemon=True)
    switch = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)  # the interpreter changes thread every 10 us, not 5 ms: the threads interleave
    try:
        trainer.start()
        for thread in loggers:
            thread.start()
        _join(*loggers, seconds=240)
        stop.set()
        _join(trainer)
    finally:
        sys.setswitchinterval(switch)
    _step(model, opt)  # the last values pending go on a step
    session.close()
    assert not errors, errors[:3]
    assert not getattr(session, "_scalars_lock_lost", False)
    assert len(_by_step(session)) > 10  # steps did end while the values came (each thread waited for 10)
    seen: dict[str, int] = {}
    for row in _by_step(session).values():
        for key in row:
            seen[key] = seen.get(key, 0) + 1
    expected = {f"{p}{t}/{i}" for p in "mu" for t in (0, 1) for i in range(each)}
    assert set(seen) == expected, (len(expected - set(seen)), sorted(expected - set(seen))[:5])
    assert all(n == 1 for n in seen.values())


def test_a_step_ending_while_a_log_is_writing_keeps_the_value(wandb_):
    """A thread's `session.log` is held just before it writes into the step in progress while the training thread (here
    a third thread) ends that step, with `every=1`, so the step's row is copied for the writer at once. The value must
    be on one step's record. On 2fb75ebc the step ended under the held write and the value went into a row already
    copied: it was on no record and nothing was said. Now the write holds the session's scalars lock and the step's
    end waits for it."""
    session, model, opt = _open(every=1, run_id="commit")
    _step(model, opt)
    gates = {"user": _Gate("user", lambda: session.log({"held": 0.5}))}
    session._pending_scalars = _Seam(session._pending_scalars, gates)
    ended = threading.Event()

    def end_step():
        _step(model, opt)
        ended.set()

    trainer = threading.Thread(target=end_step, name="train", daemon=True)
    gates["user"].thread.start()
    assert gates["user"].arrived.wait(WAIT)  # held inside its write
    trainer.start()
    ended.wait(BLOCKED)  # on 2fb75ebc the step ends here; now it waits for the write
    gates["user"].go.set()
    _join(gates["user"].thread, trainer)
    assert not gates["user"].error, gates["user"].error
    _step(model, opt)
    session.close()
    holding = [step for step, row in _by_step(session).items() if "held" in row]
    assert len(holding) == 1, _by_step(session)


def test_a_mirrored_value_and_its_marks_move_with_the_step_they_were_chosen_for(wandb_):
    """The mirror names where its values go by the count of steps ended and takes the row by that name, under the
    scalars lock; a step's end moves the row on and counts the step under the same lock. Here the tracker's call is
    held after it has read the count and before it reads the row, while a third thread ends the step: the step's end
    waits, the value is on the step it was chosen for, and the tracker's next value of the key, on the next step,
    is recorded there. With the step's end outside the lock (b1baf424's freeze aside) the first value went on the
    next step under the previous step's name, and the next one was then refused as an explicit value."""
    session, model, opt = _open()
    _step(model, opt)
    _step(model, opt)
    gate = _Gate("mirror", lambda: wandb_.module.log({"k": 0.9}))

    class Watched(type(session)):
        @property
        def _pending_scalars(self):
            if threading.current_thread().name == "mirror":
                gate.hold()  # before the row is read: the count already is
            return self.__dict__["_watched_row"]

        @_pending_scalars.setter
        def _pending_scalars(self, row):
            self.__dict__["_watched_row"] = row

    session.__dict__["_watched_row"] = session.__dict__.pop("_pending_scalars")
    session.__class__ = Watched
    ended = threading.Event()

    def end_step():
        _step(model, opt)
        ended.set()

    trainer = threading.Thread(target=end_step, name="train", daemon=True)
    gate.thread.start()
    assert gate.arrived.wait(WAIT)
    trainer.start()
    ended.wait(BLOCKED)
    gate.go.set()
    _join(gate.thread, trainer)
    assert not gate.error, gate.error
    wandb_.module.log({"k": 0.8})
    _step(model, opt)
    session.close()
    steps = _by_step(session)
    assert (steps[2].get("k"), steps[3].get("k")) == (0.9, 0.8), steps


@pytest.mark.parametrize("call", [lambda s: s.log({}), lambda s: s.log()], ids=["empty", "none"])
def test_an_empty_log_with_no_step_in_memory_is_nothing(wandb_, call):
    """`session.log({})` and `session.log()` under "eval" before the first step record nothing, say nothing and
    raise nothing, as on 2fb75ebc (the first form of the locked write raised IndexError there)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session, model, opt = _open()
        with session.phase("eval"):
            call(session)
        session.close()
    assert [str(w.message) for w in caught if "left out" in str(w.message)] == []


# ---- inside a compiled function, a flush, and the lock itself ------------------------------------------------------


@pytest.mark.parametrize("pinned", [False, True], ids=["blocking", "pinned"])
@pytest.mark.parametrize("first", ["log", "flush"])
def test_a_late_value_logged_on_another_thread_during_a_flush_is_kept_or_said(monkeypatch, wandb_, pinned, first):
    """Under "eval" a value goes on the newest step, whose row a flush on the training thread copies for the writer
    and then drops. A `session.log` on another thread at that moment, either order: the value is on the newest step's
    record once, or (the flush came first, `flush()` leaves no step in memory) it is left out with the one warning;
    never lost unsaid, never an exception. On b1baf424: "log" first raised IndexError into the logging thread (the
    flush emptied the ring under its held write), "flush" first lost the value with nothing said."""
    if pinned:
        from tensorquill import capture
        from test_pinned_flush import FakeCopies

        monkeypatch.setattr(capture, "_pinned_backend", lambda device: FakeCopies("eager"))
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=MemorySink(), run_id="flush", layers=(), grads=False, weights=False,
                                   heartbeat_seconds=None, stack_seconds=None, every=4, mirror_scalars=True,
                                   pinned_flush=pinned)
        assert session._pinned_mode is pinned
        _step(model, opt)
        _step(model, opt)
        with session.phase("eval"):
            # The flush reads the row twice: its tensors (`items()`), then a copy of it (`dict(row)`); it is held at the
            # copy, after which a write to the ring's row is one the copy does not have.
            gates = {"user": _Gate("user", lambda: session.log({"late": 0.5})),
                     "train": _Gate("train", session.flush, at=2)}
            one, two = (gates["user"], gates["train"]) if first == "log" else (gates["train"], gates["user"])
            # Only the first is held at the row; the second runs through while it is.
            session._ring_scalars[-1] = _Seam(session._ring_scalars[-1], {one.thread.name: one})
            one.thread.start()
            assert one.arrived.wait(WAIT)  # the first is at the row: the user's read it, or the flush's copy did
            two.thread.start()
            two.reached()  # the second is held behind the first now
            one.go.set()
            two.go.set()
            _join(one.thread, two.thread)
            for gate in gates.values():
                assert not gate.error, gate.error
        session.close()
    holding = [step for step, row in _by_step(session).items() if "late" in row]
    said = [str(w.message) for w in caught if "left out" in str(w.message) and "'late'" in str(w.message)]
    assert (holding, said) == ([1], []) or (holding == [] and len(said) == 1), (holding, said)
    if first == "log":
        assert holding == [1]  # the write came first: on the step it followed


def test_adding_to_the_newest_step_reads_no_tensor_under_the_lock(wandb_):
    """`_add_to_newest` (the loss of an optimizer that steps after the lead) adds a tensor to the newest step's value: a
    device operation, which must not run under the scalars lock. On b1baf424 it ran under it."""
    session, model, opt = _open()
    _step(model, opt)
    seen: list[bool] = []

    class Probe(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if getattr(func, "__name__", "") in ("add", "__add__", "__radd__"):
                seen.append(session._scalars_lock._is_owned())
            return super().__torch_function__(func, types, args, kwargs or {})

    session._ring_scalars[-1] = {**session._ring_scalars[-1], "loss": torch.tensor(1.0, dtype=torch.float64).as_subclass(Probe)}
    session._add_to_newest("loss", torch.tensor(2.0))
    assert seen and not any(seen), seen
    assert float(session._ring_scalars[-1]["loss"]) == 3.0
    session.close()


def test_a_lock_held_by_another_thread_costs_each_write_one_bounded_wait_and_nothing_is_lost(monkeypatch, wandb_):
    """A lock another thread holds past `SCALARS_LOCK_SECONDS` (a thread paused, a process stopped and resumed) costs
    each write one wait of the bound, after which that write is made without the lock, said once; nothing is
    latched (round 2 of the lane, after the review of 1d26b860: a latch turned explicit-wins off for the rest of
    the run): once the holder lets go, writes take the lock again at once, and every value is recorded."""
    import time

    from tensorquill import capture

    monkeypatch.setattr(capture, "SCALARS_LOCK_SECONDS", 1.0)
    session, model, opt = _open()
    _step(model, opt)
    taken, let_go = threading.Event(), threading.Event()

    def keep():
        session._scalars_lock.acquire()
        taken.set()
        let_go.wait(WAIT)
        session._scalars_lock.release()

    keeper = threading.Thread(target=keep, name="keeper", daemon=True)
    keeper.start()
    assert taken.wait(WAIT)
    times: list[float] = []

    def logs():
        for i in range(2):
            began = time.monotonic()
            session.log({f"v{i}": float(i)})
            times.append(time.monotonic() - began)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        logger = threading.Thread(target=logs, name="logger", daemon=True)
        logger.start()
        logger.join(WAIT)
    try:
        assert not logger.is_alive(), "a log waited for good on a lock held by another thread"
        assert all(0.9 < t < 10.0 for t in times), times  # each write waits the bound, no more
        assert len([w for w in caught if "scalars lock was not free" in str(w.message)]) == 1
    finally:
        let_go.set()
        _join(keeper)
    began = time.monotonic()
    session.log({"v2": 2.0})  # the holder let go: taken at once, under the lock
    assert time.monotonic() - began < 0.5
    _step(model, opt)
    session.close()
    assert {k: v for k, v in _by_step(session)[1].items()} == {"v0": 0.0, "v1": 1.0, "v2": 2.0}


def test_a_handler_that_logs_inside_the_steps_locked_end_does_not_wait(monkeypatch, wandb_):
    """A signal handler runs on the thread it interrupts: one that calls `session.log` while that thread holds the scalars
    lock inside a step's end (here a trace function standing in for the handler, at the line that counts the step)
    takes the lock again at once (it is re-entrant), and its value is on one record, the next step's. With a plain lock it would wait
    for `SCALARS_LOCK_SECONDS` and take the lock as lost."""
    import inspect
    import time

    from tensorquill import capture

    monkeypatch.setattr(capture, "SCALARS_LOCK_SECONDS", 5.0)
    session, model, opt = _open()
    _step(model, opt)
    commit = inspect.unwrap(capture.Session._commit_scalars)
    code = commit.__code__
    source, first = inspect.getsourcelines(commit)
    line = first + next(i for i, text in enumerate(source) if text.strip() == "self._steps_committed += 1")
    fired: list[float] = []

    def local(frame, event, arg):
        if event == "line" and frame.f_lineno == line and not fired:
            assert session._scalars_lock._is_owned()
            began = time.monotonic()
            session.log({"from_handler": 1.0})
            fired.append(time.monotonic() - began)
        return local

    previous = sys.gettrace()
    sys.settrace(lambda frame, event, arg: local if frame.f_code is code else None)
    try:
        _step(model, opt)
    finally:
        sys.settrace(previous)
    assert fired and fired[0] < 2.5, fired  # a plain lock waits the whole bound, 5 s
    _step(model, opt)
    session.close()
    # Logged after the step's row moved on (the line counts the step): on the next step, once.
    assert [step for step, row in _by_step(session).items() if "from_handler" in row] == [2]


@pytest.mark.parametrize("pinned", [False, True], ids=["blocking", "pinned"])
def test_the_writer_thread_never_takes_the_scalars_lock(monkeypatch, wandb_, pinned):
    """The lock is taken by the threads that log and by the training thread; the writer thread writes copies made on
    the training thread and never takes it (so training never waits on the writer through it). Every taking of the
    lock is recorded by thread name, through flushes, held steps, an evaluation and close(); and no taking happens
    inside a module's forward, so the forward hooks never take it."""
    from tensorquill import capture

    if pinned:
        from test_pinned_flush import FakeCopies

        monkeypatch.setattr(capture, "_pinned_backend", lambda device: FakeCopies("late"))
    real = threading.RLock

    class Recording:
        """Each lock made while `init` runs records who takes it, and whether from inside a module's forward."""

        def __init__(self):
            self.lock = real()
            self.takers: set[str] = set()
            self.in_forward = 0

        def acquire(self, *args, **kwargs):
            self.takers.add(threading.current_thread().name)
            frame = sys._getframe(1)
            while frame is not None:
                if frame.f_code.co_name in ("_call_impl", "_wrapped_call_impl"):
                    self.in_forward += 1
                    break
                frame = frame.f_back
            return self.lock.acquire(*args, **kwargs)

        def release(self):
            return self.lock.release()

        def _is_owned(self):
            return self.lock._is_owned()

        def locked(self):  # Python 3.14's threading.Condition takes it from its lock
            return self.lock.locked()

        def __enter__(self):
            return self.acquire()

        def __exit__(self, *exc):
            self.release()

    monkeypatch.setattr(capture.threading, "RLock", Recording)
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = tensorquill.init(model, sink=MemorySink(), run_id="writer", layers=(), grads=False, weights=False,
                               heartbeat_seconds=None, stack_seconds=None, every=2, mirror_scalars=True,
                               pinned_flush=pinned)
    monkeypatch.setattr(capture.threading, "RLock", real)
    assert isinstance(session._scalars_lock, Recording)
    for i in range(7):
        session.log({"loss": float(i)})
        wandb_.module.log({"m": float(i)})
        _step(model, opt)
        if i == 3:
            with session.phase("eval"):
                session.log({"eval/loss": 1.0})
            session.flush()
    session.close()
    assert len(_by_step(session)) == 7
    takers = session._scalars_lock.takers
    assert "MainThread" in takers and not any("writer" in name for name in takers), takers
    assert session._scalars_lock.in_forward == 0  # no forward hook (nor anything a forward calls) takes it


def test_a_hand_over_cut_short_leaves_no_mark_that_makes_writes_wait(monkeypatch, wandb_):
    """A hand-over marks its thread (`_freeze_scalars`) so a write to the newest row from another thread waits for it.
    An exception raised into the training thread at any line of that marking (a signal handler's; here a trace
    function standing in) must not leave the mark behind: on 5a8cf4d9 a cut after the count went up left it, and
    every later log under "eval" on another thread waited the whole bound, 3 s here."""
    import inspect
    import time

    from tensorquill import capture

    monkeypatch.setattr(capture, "SCALARS_FLUSH_SECONDS", 3.0, raising=False)
    # A cut between the lock's taking and its giving back leaves the lock itself taken: that costs one wait of
    # its bound, 0.5 s here, and the session writes without it from then on (as designed, `_hold_scalars`).
    monkeypatch.setattr(capture, "SCALARS_LOCK_SECONDS", 0.5)
    freeze = inspect.unwrap(capture.Session._freeze_scalars)
    code = freeze.__code__
    source, first = inspect.getsourcelines(freeze)
    body = [first + i for i, text in enumerate(source) if text.strip() and not text.strip().startswith(("def ", '"""', "#"))
            and i > next(i for i, t in enumerate(source) if t.strip().endswith('"""') and i > 0)]

    class Cut(BaseException):
        """As a signal handler's exception (KeyboardInterrupt, SystemExit) is: not an Exception, so it goes on."""

    slow = []
    for line in body:
        session, model, opt = _open(run_id=f"cut-{line}")
        _step(model, opt)
        _step(model, opt)
        fired = []

        def local(frame, event, arg, line=line, fired=fired):
            if event == "line" and frame.f_lineno == line and not fired:
                fired.append(line)
                raise Cut(line)
            return local

        previous = sys.gettrace()
        sys.settrace(lambda frame, event, arg: local if frame.f_code is code else None)
        try:
            session.flush()
        except Cut:
            pass
        finally:
            sys.settrace(previous)
        with session.phase("eval"):
            took = []
            thread = threading.Thread(target=lambda: (took.append(time.monotonic()), session.log({"after": 1.0}),
                                                      took.append(time.monotonic())), name="late", daemon=True)
            thread.start()
            _join(thread)
        session.close()
        if took[1] - took[0] > 1.5:
            slow.append((line, round(took[1] - took[0], 2)))
    assert slow == [], f"a log waited on a mark left behind, cut at these lines: {slow}"


def test_a_mark_left_by_a_thread_that_never_gave_it_back_is_forgotten(monkeypatch, wandb_):
    """A hand-over's mark whose thread never gave it back (a thread that died in it) makes one write wait at most
    `SCALARS_FLUSH_SECONDS` and is then forgotten: on 5a8cf4d9 it stayed and every later write waited again."""
    from tensorquill import capture

    monkeypatch.setattr(capture, "SCALARS_FLUSH_SECONDS", 0.3, raising=False)
    session, model, opt = _open()
    _step(model, opt)
    gone = -1  # no live thread has it (a real dead thread's number is given again to the next thread made)
    session._freezers[gone] = 1  # as a hand-over on a thread that ended inside it would leave it
    with session.phase("eval"):
        logger = threading.Thread(target=lambda: session.log({"late": 1.0}), name="late", daemon=True)
        logger.start()
        _join(logger)
    assert gone not in session._freezers
    session.close()
    assert _by_step(session)[0]["late"] == 1.0


def test_a_compiled_function_run_twice_in_a_step_while_another_thread_logs(wandb_):
    """A compiled function run twice in one step, with another thread's `session.log` made between the second run's
    guards and its write (a backend that runs it there): nothing is raised into training and the step keeps the last
    value logged and the other thread's."""
    session, model, opt = _open()
    runs = [0]

    def backend(gm, inputs):
        def run(*args):
            runs[0] += 1
            if runs[0] % 2 == 0:  # the second run of a step
                other = threading.Thread(target=lambda: session.log({"other": 1.0}), name="other", daemon=True)
                other.start()
                _join(other)
            return gm.forward(*args)
        return run

    torch._dynamo.reset()

    @torch.compile(backend=backend)
    def forward(x, value):
        loss = model(x).sum()
        session.log({"k": value})
        return loss

    try:
        for step in range(3):
            for micro in range(2):
                forward(torch.ones(2, 4), float(step * 10 + micro)).backward()
            opt.step()
            opt.zero_grad()
        session.close()
    finally:
        torch._dynamo.reset()
    assert [(row["k"], row["other"]) for _, row in sorted(_by_step(session).items())] == [(1.0, 1.0), (11.0, 1.0),
                                                                                        (21.0, 1.0)]


def test_a_log_that_meets_close_is_kept_or_taken_as_after_it(wandb_):
    """A `session.log` that passed its check of a closed session before `close()` began and writes after `close()` put
    the pending values on the last step: it is taken as logged after `close()`, which records nothing and says
    nothing, as `log()` after `close()` always does. Nothing raises, on either thread."""
    session, model, opt = _open()
    _step(model, opt)
    real = session._scalar_values
    inside, go_on = threading.Event(), threading.Event()

    def held(items):
        out = real(items)
        if threading.current_thread().name == "late":
            inside.set()
            assert go_on.wait(WAIT)
        return out

    session._scalar_values = held
    errors = []

    def late():
        try:
            session.log({"late": 1.0})
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        thread = threading.Thread(target=late, name="late", daemon=True)
        thread.start()
        assert inside.wait(WAIT)
        session.close()
        go_on.set()
        _join(thread)
    assert errors == []
    assert all("late" not in row for row in _by_step(session).values())
    assert [str(w.message) for w in caught if "'late'" in str(w.message)] == []


# ---- 5. two sessions, one tracker ---------------------------------------------------------------------------------


def test_two_sessions_and_one_tracker_on_several_threads(wandb_):
    """Two sessions mirror one tracker while each steps on its own thread and a thread logs into each: each session's
    records hold every mirrored value and its own logged values only, nothing hangs, and while the mirror writes
    into one session it holds no other session's lock (the mirror takes one session's lock at a time)."""
    first, model_a, opt_a = _open(every=4, run_id="first")
    torch.manual_seed(1)
    model_b = nn.Linear(4, 1)
    second = tensorquill.init(model_b, sink=MemorySink(), run_id="second", layers=(), grads=False, weights=False,
                              heartbeat_seconds=None, stack_seconds=None, every=4, mirror_scalars=True)
    opt_b = torch.optim.SGD(model_b.parameters(), lr=0.01)
    each = 2000
    stop = threading.Event()
    errors: list[BaseException] = []
    held_other: list[str] = []
    sessions = (first, second)
    own = [s.log for s in sessions]

    def watching(index):
        other = sessions[1 - index]

        def log(*args, **kwargs):
            lock = getattr(other, "_scalars_lock", None)
            if lock is not None and threading.current_thread().name == "tracker" and lock._is_owned():
                held_other.append(f"{index}")
            return own[index](*args, **kwargs)
        return log

    for index, session in enumerate(sessions):
        session.log = watching(index)

    def guarded(work):
        def run():
            try:
                work()
            except BaseException as error:  # noqa: BLE001
                errors.append(error)
        return run

    stepped = threading.Condition()
    steps_done = [0, 0]

    def wait_for_steps(seen: tuple) -> tuple:
        """Every 400 values a logging thread waits (at most WAIT) for both training threads to end a step."""
        with stepped:
            stepped.wait_for(lambda: steps_done[0] > seen[0] and steps_done[1] > seen[1], WAIT)
            return tuple(steps_done)

    def tracker():
        seen = (0, 0)
        for i in range(each):
            wandb_.module.log({f"m/{i}": float(i)})
            if i % 400 == 399:
                seen = wait_for_steps(seen)

    def user(index):
        def work():
            seen = (0, 0)
            for i in range(each):
                sessions[index].log({f"u{index}/{i}": float(i)})
                if i % 400 == 399:
                    seen = wait_for_steps(seen)
        return work

    def train(model, opt, index):
        def work():
            x = torch.ones(2, 4)
            while not stop.is_set():
                model(x).sum().backward()
                opt.step()
                opt.zero_grad()
                with stepped:
                    steps_done[index] += 1
                    stepped.notify_all()
        return work

    loggers = [threading.Thread(target=guarded(tracker), name="tracker", daemon=True),
               threading.Thread(target=guarded(user(0)), name="user-0", daemon=True),
               threading.Thread(target=guarded(user(1)), name="user-1", daemon=True)]
    trainers = [threading.Thread(target=guarded(train(model_a, opt_a, 0)), name="train-0", daemon=True),
                threading.Thread(target=guarded(train(model_b, opt_b, 1)), name="train-1", daemon=True)]
    switch = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        for thread in trainers + loggers:
            thread.start()
        _join(*loggers, seconds=240)
        stop.set()
        _join(*trainers)
    finally:
        sys.setswitchinterval(switch)
    _step(model_a, opt_a)
    _step(model_b, opt_b)
    for session in sessions:
        del session.log
        session.close()
    assert not errors, errors[:3]
    assert held_other == []
    mirrored = {f"m/{i}" for i in range(each)}
    for index, session in enumerate(sessions):
        keys = [key for row in _by_step(session).values() for key in row]
        assert len(keys) == len(set(keys))
        assert set(keys) == mirrored | {f"u{index}/{i}" for i in range(each)}
        assert len(_by_step(session)) > 10  # steps did end while the values came


@pytest.mark.parametrize("pinned", [False, True], ids=["blocking", "pinned"])
def test_a_value_logged_at_its_own_step_on_another_thread_during_a_flush_is_kept(monkeypatch, pinned):
    """AUDIT A-6: `log(..., step=N)` appended its record to the pending list with no lock, and a flush on another
    thread swapped that list out: a record appended to the list the flush had already taken was lost, with nothing
    said (9 of 2.6 million records in 10 s of two real threads). The append and the flush's swap are held in order
    here: the logging thread is held inside its append until the flush has run or is seen waiting."""
    from tensorquill import capture

    if pinned:
        from test_pinned_flush import FakeCopies

        monkeypatch.setattr(capture, "_pinned_backend", lambda device: FakeCopies("eager"))
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = tensorquill.init(model, sink=MemorySink(), run_id="own-step", layers=(), grads=False, weights=False,
                               heartbeat_seconds=None, stack_seconds=None, every=4, pinned_flush=pinned)
    assert session._pinned_mode is pinned
    _step(model, opt)
    session.log({"x": 0.0}, step=100)  # one record pending, so the flush takes the list
    arrived, go = threading.Event(), threading.Event()

    class _HeldList(list):
        def append(self, item):
            if threading.current_thread().name == "user":
                arrived.set()
                go.wait(WAIT)
            super().append(item)

    session._scalar_records = _HeldList(session._scalar_records)
    user = threading.Thread(target=lambda: session.log({"x": 1.0}, step=101), name="user")
    user.start()
    assert arrived.wait(WAIT)
    flusher = threading.Thread(target=session.flush, name="train")
    flusher.start()
    flusher.join(BLOCKED)  # done here without the lock; held behind the logging thread's lock with it
    go.set()
    _join(user, flusher)
    session.close()
    assert sorted(r["step"] for r in session._sink.records if r.get("seq") is not None) == [100, 101]
