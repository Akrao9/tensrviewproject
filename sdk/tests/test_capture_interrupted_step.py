"""An exception raised into the training thread part way through TensorQuill's end of a step.

A Python signal handler runs in the main thread between two bytecodes of whatever runs there, so the exception
it raises (`sys.exit` in a SIGTERM handler, Ctrl-C's KeyboardInterrupt, an alarm's timeout) can come out of
the middle of `Session._commit` or of a hand-over of the ring to the writer. Before, such a cut left the ring's
per-step lists of unequal lengths. A cut in `_commit` after `_steps.append` and before the last append gave
the close's flush a block whose `_decode` raised IndexError on the writer (`stamps[i]`, `amps[i]`, `waits[i]`,
`data_rows[i]` or `checkpoints[i]`, by where the cut came): capture stopped as if the sink had failed ("its sink
raised IndexError"), every step of the block was lost, and the file got a stop notice and no end marker. That
is what `test_sigterm_with_a_job_handler_that_raises_closes_the_session` showed on CI on Nov 29, 2026 (Python
3.11, PyTorch 2.6, Linux): exit 143, a records file of 0 bytes, `every=50` so no block had been written. A cut
in a hand-over (`_flush_ring`, `_hold_newest`, `_release_held`, `_put`, `_enqueue`) raised the same IndexError
later, lost a block under a closed marker, or dropped the step kept back. Now the cut step is taken back whole
in `_commit`, and a hand-over cut before its item is in the queue sets the ring back (`Session._hand_over`).

How the cut is forced, with no luck involved: `sys.settrace` raises at a chosen line of the function, for every
line that runs (the sweeps); and a real signal, raised by `signal.raise_signal` from the `time.time()` call that
`_commit` makes between two of its appends, in this process and in a job that exits by it, under `with session:`
and by the `atexit` close. The sweeps also go on training after the cut, and check that each record's learning
rate and logged value are its own step's.

Not covered here, and still open: `close()` made on another thread while the training thread is in `_commit` or
a flush reads the ring as it is being changed, with the same loss (`test_a_close_from_another_thread_...`).
"""

from __future__ import annotations

import contextlib
import dis
import inspect
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture
from tensorquill.sink import JsonlSink, end_marker_path, read_end_marker

SRC = str(Path(tensorquill.__file__).resolve().parents[1])

# A value logged for the cut step is lost with it where no step is left in memory to take it, and close() says
# so in a warning (every=1, where the step before was already handed over).
pytestmark = pytest.mark.filterwarnings("ignore:TensorQuill left out the scalar")


class Cut(BaseException):
    """What the tests raise into the training thread: not an Exception, as SystemExit and KeyboardInterrupt
    are not, so no `except Exception` of the capture path takes it."""


def _code_lines(name: str) -> tuple[object, list[int]]:
    """`Session.<name>`'s code object and the lines that hold code (the decorators' wrappers taken off)."""
    func = inspect.unwrap(getattr(capture.Session, name))
    code = func.__code__
    return code, sorted({line for _, line in dis.findlinestarts(code) if line and line != code.co_firstlineno})


@contextlib.contextmanager
def _cut_at(code: object, line: int, fired: list[bool], action=None):
    """Raise `Cut` (or run `action`) in this thread when a frame of `code` is about to run `line`, once."""
    previous = sys.gettrace()

    def local(frame, event, arg):
        if event == "line" and frame.f_lineno == line and not fired[0]:
            fired[0] = True
            if action is None:
                raise Cut(f"line {line}")
            action()
        return local

    def calls(frame, event, arg):
        return local if frame.f_code is code and not fired[0] else None

    sys.settrace(calls)
    try:
        yield
    finally:
        sys.settrace(previous)


def _step(model: nn.Module, opt: torch.optim.Optimizer, session: tensorquill.Session, it: int) -> None:
    """One iteration: its learning rate and `it` logged for its step, and `evals` logged with an explicit step,
    a scalar-only record (`log(..., step=N)`), which goes to the writer with the next block."""
    for group in opt.param_groups:
        group["lr"] = 0.001 * (it + 1)
    session.log(it=it)
    session.log(evals=it, step=it)
    opt.zero_grad()
    model(torch.randn(3, 4)).sum().backward()
    opt.step()


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _run(tmp_path: Path, name: str, line: int, *, every: int, before: int, more: int, during: str = "step",
         **init) -> dict:
    """`before` steps, then one whose end is cut at `line` of `Session.<name>`, then `more` steps (the cut caught
    and training going on), then the session's close: by the cut itself when `more` is 0. With `during="flush"`
    the cut is in an explicit `flush()` after the `before` steps instead, with a scalar-only record pending;
    with `"flush_empty"` in one made with only that record pending (the ring written by a `flush()` before)."""
    code, _ = _code_lines(name)
    path = tmp_path / f"cut-{name}-{line}-{more}-{during}.jsonl"
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    fired = [False]
    with contextlib.suppress(Cut):
        with tensorquill.init(model, run_id="cut", every=every, sink=JsonlSink(path), heartbeat_seconds=None,
                              capture="full", **init) as session:
            for it in range(before):
                _step(model, opt, session, it)
            if during == "flush_empty":
                session.flush()
            if during != "step":
                session.log(flushed=1, step=before)
            try:
                with _cut_at(code, line, fired):
                    if during == "step":
                        _step(model, opt, session, before)
                    else:
                        session.flush()
            except Cut:
                if not more:
                    raise
            for it in range(before + 1, before + 1 + more):
                _step(model, opt, session, it)
    return {"fired": fired[0], "records": _records(path), "path": path, "session": session, "before": before,
            "more": more, "during": during}


def _judge(run: dict, where: str) -> None:
    """Every step before the cut written, one unbroken run of steps, each record with its own step's values
    (the learning rate set for the iteration whose value it logged), each scalar-only record logged before the
    cut or after it written once (the cut iteration's at most once), and the file closed with its marker."""
    records, session, before, more = run["records"], run["session"], run["before"], run["more"]
    rows = [r for r in records if r.get("seq") is None]
    steps = [r["step"] for r in rows]
    said = f"{where}: steps {steps}, writer_error {session.writer_error!r}"
    assert session.writer_error is None, said
    assert steps == list(range(len(steps))) and len(steps) >= before + more, said
    its = [r["scalars"]["it"] for r in rows]
    assert its == sorted(set(its)), said
    for record in rows:
        assert record["lr"] == [pytest.approx(0.001 * (record["scalars"]["it"] + 1))], f"{said}: {record}"
    evals = [r["scalars"]["evals"] for r in records if r.get("seq") is not None and "evals" in r["scalars"]]
    assert len(evals) == len(set(evals)), f"{said}: scalar-only records {evals}"
    logged = set(range(before)) | set(range(before + 1, before + 1 + more))  # the cut iteration's: at most once
    assert logged <= set(evals) <= logged | {before}, f"{said}: scalar-only records {evals}"
    flushed = [r for r in records if r.get("seq") is not None and "flushed" in r["scalars"]]
    if run["during"] != "step":
        assert len(flushed) == 1, f"{said}: {flushed}"
    marker = read_end_marker(run["path"])
    assert marker["state"] == "closed", f"{said}: {marker}"


def _sweep(tmp_path: Path, name: str, *, least: int = 3, **kwargs) -> None:
    _, lines = _code_lines(name)
    fired = 0
    for line in lines:
        run = _run(tmp_path, name, line, **kwargs)
        if kwargs.get("pinned_flush"):
            assert run["session"]._pinned_mode
        if not run["fired"]:
            continue  # a line this path does not run (another branch)
        fired += 1
        _judge(run, f"{name} cut before line {line} ({kwargs})")
    assert fired >= least, f"the cut reached {fired} lines of {name}"


# (function, every, steps before the step whose end is cut). With every=4 the ring fills at step 3, 7, 11, ...:
# step 11's commit flushes the ring and keeps step 11 back, step 12's commit releases it. With every=1 every
# commit releases the step kept back by the one before and keeps its own back.
SWEEPS = [
    ("_commit", 50, 10),
    ("_commit", 4, 11),
    ("_commit", 1, 5),
    ("_flush_ring", 4, 11),
    ("_flush_ring", 1, 5),
    ("_hold_newest", 4, 11),
    ("_hold_newest", 1, 5),
    ("_release_held", 4, 12),
    ("_release_held", 1, 5),
    ("_clear_ring_lists", 4, 12),
    ("_put", 4, 11),
    ("_put", 1, 5),
    ("_enqueue", 4, 11),
]


@pytest.mark.parametrize("more", [0, 6], ids=["closed_by_the_cut", "training_goes_on"])
@pytest.mark.parametrize(("name", "every", "before"), SWEEPS, ids=[f"{n}-every{e}" for n, e, _ in SWEEPS])
def test_a_cut_at_any_line_loses_no_step_before_it(tmp_path, name, every, before, more):
    """On db77478, a cut after `_steps.append` in `_commit` wrote no step at all (IndexError on the writer); in
    `_flush_ring` and `_hold_newest` the same, or 8 of 11 steps under a closed marker, or a gap; in
    `_release_held`, `_clear_ring_lists`, `_put` and `_enqueue`, the held step or a block lost."""
    _sweep(tmp_path, name, every=every, before=before, more=more)


# A cut in an explicit flush(): with steps in the ring (the scalar-only records go with the block, `_put`), and
# with only a scalar-only record pending (`_put_scalar_records`, a block with no steps).
FLUSH_SWEEPS = [
    ("_flush_ring", "flush"),
    ("_put", "flush"),
    ("_enqueue", "flush"),
    ("_put_scalar_records", "flush_empty"),
    ("_put", "flush_empty"),
]


@pytest.mark.parametrize("more", [0, 6], ids=["closed_by_the_cut", "training_goes_on"])
@pytest.mark.parametrize(("name", "during"), FLUSH_SWEEPS, ids=[f"{n}-{d}" for n, d in FLUSH_SWEEPS])
def test_a_cut_in_an_explicit_flush_writes_each_record_once(tmp_path, name, during, more):
    _sweep(tmp_path, name, every=50, before=10, more=more, during=during, least=2)


PINNED_SWEEPS = [
    ("_flush_ring_pinned", 4, 11, "step"),
    ("_release_held_pinned", 4, 12, "step"),
    ("_enqueue_pending", 4, 11, "step"),
    ("_enqueue", 4, 11, "step"),
    ("_flush_ring_pinned", 1, 5, "step"),
    ("_release_held_pinned", 1, 5, "step"),
    ("_put_scalar_records_pinned", 50, 10, "flush_empty"),
    ("_enqueue_pending", 50, 10, "flush_empty"),
]


@pytest.mark.parametrize("more", [0, 6], ids=["closed_by_the_cut", "training_goes_on"])
@pytest.mark.parametrize(("name", "every", "before", "during"), PINNED_SWEEPS,
                         ids=[f"{n}-every{e}-{d}" for n, e, _, d in PINNED_SWEEPS])
def test_a_cut_on_the_pinned_path_loses_no_step_before_it(tmp_path, monkeypatch, name, every, before, during, more):
    """The pinned flush's training-thread half, with the CPU stand-in for the CUDA copier."""
    from test_pinned_flush import FakeCopies

    monkeypatch.setattr(capture, "_pinned_backend", lambda device: FakeCopies("late"))
    _sweep(tmp_path, name, every=every, before=before, more=more, during=during, pinned_flush=True, least=1)


class _SignalingTime:
    """`capture.time` with a `time()` that raises `signum` in this process on the `at`-th call made by
    `_commit` (the one between its `_ring_lr` and `_ring_ts` appends): the handler runs as that call returns."""

    def __init__(self, at: int, signum: int) -> None:
        self.at, self.signum, self.calls = at, signum, 0

    def __getattr__(self, name: str):
        import time

        return getattr(time, name)

    def time(self) -> float:
        import time

        if sys._getframe(1).f_code.co_name == "_commit":
            self.calls += 1
            if self.calls == self.at:
                signal.raise_signal(self.signum)
        return time.time()


@pytest.mark.skipif(not hasattr(signal, "SIGTERM"), reason="no SIGTERM here")
def test_a_signal_whose_handler_raises_in_the_middle_of_a_step_end_loses_no_earlier_step(tmp_path, monkeypatch):
    """The CI failure's interleaving, in this process: SIGTERM arrives while `_commit` of step 9 is between two
    appends, and the handler raises. Steps 0 to 8 are written, the cut step 9 is not, and the file is closed
    with `outcome: raised`. On db77478 the file was empty and capture stopped by IndexError."""
    monkeypatch.setattr(capture, "time", _SignalingTime(at=10, signum=signal.SIGTERM))

    def stop(signum, frame):
        raise Cut("SIGTERM")

    previous = signal.signal(signal.SIGTERM, stop)
    path = tmp_path / "signal.jsonl"
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    try:
        with pytest.raises(Cut):
            with tensorquill.init(model, run_id="signal", every=50, sink=JsonlSink(path), heartbeat_seconds=None,
                                  capture="full") as session:
                for it in range(20):
                    _step(model, opt, session, it)
    finally:
        signal.signal(signal.SIGTERM, previous)
    records = _records(path)
    assert session.writer_error is None, repr(session.writer_error)
    rows = [r for r in records if r.get("seq") is None]
    assert [r["step"] for r in rows] == list(range(9))
    assert [r["scalars"]["it"] for r in rows] == list(range(9))
    marker = json.loads(end_marker_path(path).read_text())
    assert read_end_marker(path)["state"] == "closed" and marker["outcome"] == "raised"


_JOB = textwrap.dedent('''
    import signal, sys
    from pathlib import Path
    import torch
    from torch import nn
    import tensorquill
    from tensorquill import capture
    from tensorquill.sink import JsonlSink
    path, form = Path(sys.argv[1]), sys.argv[2]

    class SignalingTime:
        def __init__(self):
            self.calls = 0
        def __getattr__(self, name):
            import time
            return getattr(time, name)
        def time(self):
            import time
            if sys._getframe(1).f_code.co_name == "_commit":
                self.calls += 1
                if self.calls == 10:
                    signal.raise_signal(signal.SIGTERM)
            return time.time()

    def stop(signum, frame):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, stop)
    capture.time = SignalingTime()
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    def train(session):
        for i in range(10_000):
            opt.zero_grad()
            model(torch.randn(3, 4)).sum().backward()
            opt.step()

    session = tensorquill.init(model, run_id="term", every=50, sink=JsonlSink(path), heartbeat_seconds=None,
                               capture="full")
    if form == "with":
        with session:
            train(session)
    else:
        train(session)  # closed by the atexit close
''')


@pytest.mark.skipif(not hasattr(signal, "SIGTERM") or sys.platform == "win32", reason="no SIGTERM to a process here")
@pytest.mark.parametrize("form", ["with", "atexit"])
def test_a_job_whose_sigterm_handler_raises_inside_a_step_end_writes_every_earlier_step(tmp_path, form):
    """The CI job's shape (`every=50`, a handler that raises SystemExit(143)), with the signal sent from inside
    `_commit` of step 9 instead of after 0.2 s, under `-W error`: exit 143, steps 0 to 8 written and the file
    closed, both when `with session:` closes it and when the `atexit` close does. On db77478: a records file
    of 0 bytes, a stop notice, no end marker and "its sink raised IndexError" on standard error."""
    path = tmp_path / f"term-{form}.jsonl"
    env = {**os.environ, "PYTHONPATH": SRC}
    env.pop("PYTHONWARNINGS", None)
    job = subprocess.run([sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy", "-c", _JOB,
                          str(path), form], capture_output=True, text=True, env=env, timeout=120)
    said = f"exit {job.returncode}, standard error:\n{job.stderr}"
    assert job.returncode == 143, said
    assert [r["step"] for r in _records(path)] == list(range(9)), said
    assert read_end_marker(path)["state"] == "closed", said
    assert "IndexError" not in job.stderr and "stopped capturing" not in job.stderr, said


@pytest.mark.filterwarnings("ignore:TensorQuill stopped capturing")
@pytest.mark.xfail(strict=True, reason="open: close() on another thread reads the ring while the training "
                                       "thread is changing it, and nothing orders the two")
def test_a_close_from_another_thread_in_the_middle_of_a_step_end_loses_no_earlier_step(tmp_path):
    """The same loss by another way in: `close()` made on another thread (README: a close on purpose while
    `train()` runs, "from another callback, or from another thread") while the training thread's `_commit` is
    between its appends. A thread switch can land there; it is forced here by running the close at that line.
    The close's flush hands the writer the half-made ring, `_decode` raises IndexError, and no step is written."""
    code, lines = _code_lines("_commit")
    line = next(n for n in lines if "self._ring_lr.append" in inspect.getsource(capture).splitlines()[n - 1])
    path = tmp_path / "thread.jsonl"
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    fired = [False]
    session = tensorquill.init(model, run_id="thread", every=50, sink=JsonlSink(path), heartbeat_seconds=None,
                               capture="full")

    def close_elsewhere():
        closer = threading.Thread(target=session.close)
        closer.start()
        closer.join()

    for it in range(10):
        _step(model, opt, session, it)
    with _cut_at(code, line, fired, action=close_elsewhere):
        _step(model, opt, session, 10)
    assert fired[0]
    assert session.writer_error is None, repr(session.writer_error)
    assert [r["step"] for r in _records(path) if r.get("seq") is None] == list(range(10))
