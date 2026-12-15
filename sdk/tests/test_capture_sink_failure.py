"""A sink that fails or lags stops capture and training goes on (C03), the writer queue's size, the
stop's warning, and a stopped session that is freed like any other.
"""

from __future__ import annotations

import gc
import json
import logging
import sys
import threading
import time
import warnings
import weakref
from datetime import timedelta
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.optim.optimizer import (
    _global_optimizer_post_hooks,
    _global_optimizer_pre_hooks,
)

import tensorquill
from tensorquill import capture


# ==== Lane U1: C03 and its trigger ================================================================
# Lane U1: ways the capture session could still raise into, block or change a training run.
# Each test failed on `main` at 1767a4a and passes with the lane's change in `capture.py`.


DEADLINE = 20.0  # seconds; a blocked call never returns, so a deadline is the only way to see it


# --- C03, decided by the author: a failing or lagging sink stops capture, training goes on --------


class FailingSink(tensorquill.MemorySink):
    """Writes the first `good` blocks, then raises on every write, as a disk that fills up."""

    def __init__(self, good: int = 0) -> None:
        super().__init__()
        self.good = good

    def write(self, records):
        if self.good <= 0:
            raise OSError("disk gone")
        self.good -= 1
        super().write(records)


class FailingJsonl(tensorquill.JsonlSink):
    def __init__(self, path: Path, good: int) -> None:
        super().__init__(path)
        self.good = good

    def write(self, records):
        if self.good <= 0:
            raise OSError("disk gone")
        self.good -= 1
        super().write(records)


class StuckSink(tensorquill.MemorySink):
    """A sink whose `write` never returns until the test lets it go, as a hung network filesystem."""

    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()

    def write(self, records):
        self.release.wait()
        super().write(records)


def _stopped_by_a_failing_sink(model: nn.Module, opt: torch.optim.Optimizer, **init) -> capture.Session:
    """A session whose sink fails at its first write, stepped until capture has stopped: the writer
    keeps the error and the next step on the training thread turns it into the stop (`_commit`)."""
    session = tensorquill.init(model, sink=FailingSink(), every=1, **init)
    deadline = time.monotonic() + DEADLINE
    while not session._stopped and time.monotonic() < deadline:
        opt.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        opt.step()
        if session._error is None:
            time.sleep(0.01)  # give the writer thread its turn
    assert session._stopped
    return session


def _train_plain(sink: object | None, steps: int = 30, every: int = 1) -> tuple[torch.Tensor, object]:
    torch.manual_seed(0)
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    session = tensorquill.init(model, sink=sink, every=every) if sink is not None else None
    for _ in range(steps):
        opt.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        opt.step()
    if session is not None:
        session.close()
    return model.weight.detach().clone(), session


@pytest.mark.parametrize("errors", [False, True], ids=["plain", "warnings-as-errors"])
@pytest.mark.parametrize("every", [1, 4])
def test_a_failing_sink_stops_capture_and_every_step_runs_as_without_tensorquill(errors, every, caplog):
    without, _ = _train_plain(None)
    with warnings.catch_warnings(record=not errors) as said, caplog.at_level(logging.WARNING, logger="tensorquill"):
        warnings.simplefilter("error" if errors else "always")
        with_tq, session = _train_plain(FailingSink(good=2), every=every)
    assert torch.equal(without, with_tq)
    assert isinstance(session.writer_error, OSError) and str(session.writer_error) == "disk gone"
    told = [str(w.message) for w in said if "TensorQuill" in str(w.message)] if not errors else [
        r.getMessage() for r in caplog.records]
    assert len(told) == 1 and "stopped capturing" in told[0] and "OSError: disk gone" in told[0]


def test_the_users_own_exception_comes_out_unchanged_after_the_sink_failed():
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    mine = LookupError("the user's own training error")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(LookupError) as raised:
            with tensorquill.init(model, sink=FailingSink(), every=1) as session:
                for _ in range(3):
                    opt.zero_grad()
                    model(torch.ones(2, 4)).sum().backward()
                    opt.step()
                raise mine
    assert raised.value is mine and raised.value.__context__ is None
    assert isinstance(session.writer_error, OSError)


def test_a_sink_that_never_returns_holds_neither_training_nor_close(monkeypatch):
    monkeypatch.setattr(capture, "QUEUE_STEPS", 8)  # fill the queue in 8 steps rather than 400
    sink = StuckSink()
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    done: list[str] = []

    def run() -> None:
        session = tensorquill.init(model, sink=sink, every=1)
        for _ in range(capture._queue_blocks(1) * 4):
            opt.zero_grad()
            model(torch.ones(2, 4)).sum().backward()
            opt.step()
        done.append("trained")
        session.close()
        done.append(str(session.writer_error))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(DEADLINE)
    sink.release.set()  # let the writer thread go, so it ends with the test
    assert not worker.is_alive(), f"held: {done}"
    assert done[0] == "trained" and "behind training" in done[1]


def test_after_a_stop_no_end_marker_the_cause_kept_and_exactly_one_warning(tmp_path):
    path = tmp_path / "run.rank0.jsonl"
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=FailingJsonl(path, good=3), run_id="run", every=1)
        for _ in range(10):
            opt.zero_grad()
            model(torch.ones(2, 4)).sum().backward()
            opt.step()
        session.log({"loss": 1.0})
        session.flush()
        session.close()
    assert not (tmp_path / "run.rank0.end.json").exists()
    assert isinstance(session.writer_error, OSError)
    assert len([w for w in said if "TensorQuill" in str(w.message)]) == 1
    steps = [json.loads(line)["step"] for line in path.read_text().splitlines()]
    assert steps == [0, 1, 2]  # an unbroken run of steps, then nothing


# The test above passes or fails by how far the writer thread has got (about 5 runs in 2,000 fail,
# lane AR-5): whether the session has learnt of the sink's failure before `close()` takes the
# scalar logged after the last step as pending. The tests below force each order, with no sleep and
# no luck: a sink that holds its failing write until the test lets it go.

STOPPED = "TensorQuill stopped capturing for this session"


LEFT_OUT_AT_CLOSE = "it was still pending at close() after flush() with no training step since"


class GatedFailingJsonl(tensorquill.JsonlSink):
    """`good` writes, then one that waits for `gate` and raises; `raised` is set just before it raises."""

    def __init__(self, path: Path, good: int) -> None:
        super().__init__(path)
        self.good = good
        self.gate = threading.Event()
        self.raised = threading.Event()

    def write(self, records):
        if self.good <= 0:
            assert self.gate.wait(DEADLINE), "never let go"
            self.raised.set()
            raise OSError("disk gone")
        self.good -= 1
        super().write(records)


def _ten_steps(model: nn.Module, opt: torch.optim.Optimizer) -> None:
    for _ in range(10):
        opt.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        opt.step()


def _tq(said) -> list[str]:
    return [str(w.message) for w in said if "TensorQuill" in str(w.message)]


def _steps_of(path: Path) -> list[int]:
    return [json.loads(line)["step"] for line in path.read_text().splitlines()]


def test_a_stop_known_before_log_is_the_one_thing_said(tmp_path):
    """Order 1: the session has learnt of the sink's failure (it has stopped) before `log`. Today and
    after: `log`, `flush()` and `close()` do nothing, and the stop's warning is the one thing said."""
    path = tmp_path / "run.rank0.jsonl"
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=FailingJsonl(path, good=3), run_id="run", every=1)
        deadline = time.monotonic() + DEADLINE
        while not session._stopped and time.monotonic() < deadline:  # as `_stopped_by_a_failing_sink`
            _ten_steps(model, opt)
        assert session._stopped
        session.log({"loss": 1.0})
        session.flush()
        session.close()
    said = _tq(said)
    assert len(said) == 1 and said[0].startswith(STOPPED), said
    assert isinstance(session.writer_error, OSError)
    assert not (tmp_path / "run.rank0.end.json").exists()
    assert _steps_of(path) == [0, 1, 2]


def test_a_sink_that_fails_after_flush_and_before_close_leaves_the_stop_as_the_one_thing_said(tmp_path):
    """Order 2: the sink's failure comes after `log` and `flush()` (the session has not learnt of it,
    so `log` took the scalar as pending), and before `close()`. The rule (the coordinator's): once
    capture has stopped for a cause, a scalar still pending at `close()` is not reported as left out
    for want of a training step; the stop's warning is the one thing said.

    Before lane AR-5's change (part 2 b), `close()` said two things here, in this order: "TensorQuill left out the
    scalar 'loss': it was still pending at close() after flush() with no training step since, ...",
    and then the stop's warning, "TensorQuill stopped capturing for this session: its sink raised
    OSError: disk gone. ..." The first gives a reason that is not why the value was lost."""
    path = tmp_path / "run.rank0.jsonl"
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sink = GatedFailingJsonl(path, good=3)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=sink, run_id="run", every=1)
        _ten_steps(model, opt)
        session.log({"loss": 1.0})
        session.flush()
        assert not session._stopped and session._pending_scalars  # the session has not learnt of it
        sink.gate.set()
        assert sink.raised.wait(DEADLINE)  # the sink has failed before close() begins
        session.close()
    said = _tq(said)
    assert not any(LEFT_OUT_AT_CLOSE in message for message in said), said
    assert len(said) == 1 and said[0].startswith(STOPPED), said
    assert isinstance(session.writer_error, OSError)
    assert not (tmp_path / "run.rank0.end.json").exists()
    assert _steps_of(path) == [0, 1, 2]


def test_a_sink_that_fails_inside_close_leaves_the_stop_as_the_one_thing_said(tmp_path):
    """Order 3: the sink's failure comes inside `close()`, once `close()` has taken the scalar as
    pending and waits for the writer. The same rule as order 2.

    Before lane AR-5's change (part 2 b), `close()` said the same two things as in order 2."""
    path = tmp_path / "run.rank0.jsonl"
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sink = GatedFailingJsonl(path, good=3)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=sink, run_id="run", every=1)
        _ten_steps(model, opt)
        session.log({"loss": 1.0})
        session.flush()
        worker, join = session._worker, session._worker.join

        def let_go_then_join(timeout=None):  # close() waits for the writer here, after the scalar
            sink.gate.set()
            return join(timeout)

        worker.join = let_go_then_join
        session.close()
    assert sink.raised.is_set()
    said = _tq(said)
    assert not any(LEFT_OUT_AT_CLOSE in message for message in said), said
    assert len(said) == 1 and said[0].startswith(STOPPED), said
    assert isinstance(session.writer_error, OSError)
    assert not (tmp_path / "run.rank0.end.json").exists()
    assert _steps_of(path) == [0, 1, 2]


@pytest.mark.parametrize("kind", ["jsonl", "memory"])
def test_with_no_stop_a_scalar_pending_at_close_is_still_said_left_out_once_at_the_close(tmp_path, kind):
    """A guard: with no stop, a scalar logged after `flush()` with no training step since is left out
    at `close()`, said once (`WAVE_AL_CONTRACT.md` section Q5), pointing at the `close()` call."""
    sink = tensorquill.JsonlSink(tmp_path / "run.rank0.jsonl") if kind == "jsonl" else tensorquill.MemorySink()
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=sink, run_id="run", every=1)
        _ten_steps(model, opt)
        session.log({"loss": 1.0})
        session.flush()
        session.close(); line = sys._getframe().f_lineno  # noqa: E702
    found = [w for w in said if "TensorQuill" in str(w.message)]
    assert len(found) == 1 and LEFT_OUT_AT_CLOSE in str(found[0].message), [str(w.message) for w in found]
    assert (Path(found[0].filename).name, found[0].lineno) == (Path(__file__).name, line)
    assert session.writer_error is None
    if kind == "jsonl":
        assert (tmp_path / "run.rank0.end.json").exists()


def test_after_a_stop_the_optimizer_hooks_do_nothing_and_close_takes_them_off():
    before = (len(_global_optimizer_pre_hooks), len(_global_optimizer_post_hooks))
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = _stopped_by_a_failing_sink(model, opt)
    hooks = [_global_optimizer_pre_hooks.get(h.id) for h in session._optimizer_handles]
    hooks += [_global_optimizer_post_hooks.get(h.id) for h in session._optimizer_handles]
    assert capture._noop_hook in hooks
    session.close()
    assert (len(_global_optimizer_pre_hooks), len(_global_optimizer_post_hooks)) == before


def test_what_the_heartbeat_reads_stays_live_after_a_stop():
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = _stopped_by_a_failing_sink(model, opt)
    session.set_phase("eval")
    session.tick()
    assert session._phase == "eval" and session._ticks == 1
    with session.phase("checkpoint"):
        assert session._phase == "checkpoint"
    assert session._phase == "eval"
    session.close()


def test_close_returns_within_its_bound_when_the_last_write_is_slow(monkeypatch, tmp_path):
    monkeypatch.setattr(capture, "CLOSE_SECONDS", 0.3)
    path = tmp_path / "slow.rank0.jsonl"
    release = threading.Event()

    class Slow(tensorquill.JsonlSink):
        def write(self, records):
            release.wait()
            super().write(records)

    session = tensorquill.init(nn.Linear(2, 2), sink=Slow(path), run_id="slow", every=50, auto_step=False)
    session.step()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        started = time.monotonic()
        session.close()
        took = time.monotonic() - started
    release.set()
    assert took < 0.3 + capture.STOPPED_CLOSE_SECONDS + 1.0
    assert "had not finished" in str(session.writer_error)
    assert not (tmp_path / "slow.rank0.end.json").exists()
    assert len([w for w in said if "TensorQuill" in str(w.message)]) == 1


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_a_stop_causes_no_graph_break_and_no_recompile(toy_moe, backend):
    """The forward hooks stay as they are after a stop: nothing they read under `torch.compile`
    changes, so the compiled model is neither traced again nor broken."""
    sink = FailingSink(good=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(toy_moe, sink=sink, every=1, capture="full", routers={"router": 4})
        compiled = torch.compile(toy_moe, backend=backend)
        opt = torch.optim.SGD(toy_moe.parameters(), lr=0.01)
        torch._dynamo.utils.counters.clear()
        with torch._dynamo.config.patch(error_on_recompile=True):
            for _ in range(8):
                opt.zero_grad()
                compiled(torch.randn(16, 8)).sum().backward()
                opt.step()
        session.close()
    assert session._stopped and isinstance(session.writer_error, OSError)
    assert dict(torch._dynamo.utils.counters["graph_break"]) == {}
    assert torch._dynamo.utils.counters["frames"]["ok"] >= 1
    assert [r["step"] for r in sink.records] == [0, 1]


STOPPED_RANK_LIMIT = 120.0  # seconds from the spawn the test waits for both ranks


STOPPED_RANK_STACKS = 100.0  # seconds after its start a worker still running dumps every thread's stack


def _progress(out_dir, rank, what: str) -> None:
    """One line in `progress<rank>`: wall-clock time, pid, what the rank is about to do or has done.
    The file is opened, appended to and closed each time, so the line is on disk whatever the
    process does next (waits for good, or is terminated by the test). The test prints these when
    a rank does not finish: CI job 136014937059 timed out here once with no output from either
    rank, so nothing said where each one was."""
    import os

    with open(Path(out_dir) / f"progress{rank}", "a") as file:
        file.write(f"{time.time():.3f} pid {os.getpid()}: {what}\n")


def _stopped_rank_worker(rank, store_path, out_dir):
    import atexit
    import faulthandler
    import signal

    import torch.distributed as dist

    def say(what: str) -> None:
        _progress(out_dir, rank, what)

    say("worker started")
    # Where every thread is, written from C without the GIL (so also while blocked in gloo or the
    # store): once on its own STOPPED_RANK_STACKS s in, and again when the test, giving up, sends
    # SIGUSR1. faulthandler keeps the file open for as long as it needs it.
    stacks = open(Path(out_dir) / f"stacks{rank}", "w")
    faulthandler.dump_traceback_later(STOPPED_RANK_STACKS, file=stacks)
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, file=stacks, all_threads=True)
    # A worker that dies of a signal says where too. In CI on Nov 20, 2026 (`73eac65`, Python 3.11,
    # PyTorch 2.15) rank 0 aborted after this function had returned ("terminate called without an
    # active exception", SIGABRT) and nothing was dumped: the two lines below are for the next time.
    faulthandler.enable(file=stacks, all_threads=True)
    atexit.register(lambda: say("atexit: the interpreter is shutting down; threads alive: "
                                + ", ".join(sorted(t.name for t in threading.enumerate()))))
    # Any gather the session enters, logged on the way in and out and passed through unchanged.
    # Since the SDK-22 wave (lane Z1) the session issues none on its own schedule, live or
    # stopped, and the agreement at init is gone: the test asserts no gather is entered at all.
    box: list = []
    real_gather = capture._spread_and_unread
    gathers = [0]

    def gather(*args, **kwargs):
        gathers[0] += 1
        n, session = gathers[0], (box[0] if box else None)
        where = "" if session is None else f" at step {session._next_step}, session stopped {session._stopped}"
        say(f"gather {n} entered{where}")
        try:
            out = real_gather(*args, **kwargs)
        except BaseException as error:
            say(f"gather {n} raised {' '.join(f'{type(error).__name__}: {error}'.split())[:300]}")
            raise
        say(f"gather {n} returned")
        return out

    capture._spread_and_unread = gather
    say("init_process_group")
    dist.init_process_group("gloo", rank=rank, world_size=2, store=dist.FileStore(store_path, 2),
                            timeout=timedelta(seconds=60))
    try:
        say("init_process_group returned")
        torch.manual_seed(0)
        model = nn.Linear(4, 2)
        path = Path(out_dir) / f"rank{rank}.jsonl"
        sink = FailingJsonl(path, good=1) if rank == 0 else tensorquill.JsonlSink(path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            say("tensorquill.init")
            session = tensorquill.init(model, run_id="r1", sink=sink, every=1, replica_group=dist.group.WORLD,
                                       replica_every=2)
            box.append(session)
            say("tensorquill.init returned")
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            for i in range(8):
                model(torch.ones(2, 4)).sum().backward()
                optimizer.step()
                optimizer.zero_grad()
                say(f"step {i} done, session stopped {session._stopped}")
            say("session.close")
            session.close()
            say(f"session.close returned, writer_error {session.writer_error!r}")
        (Path(out_dir) / f"done{rank}").write_text(str(session.writer_error))
    finally:
        say("destroy_process_group")
        dist.destroy_process_group()
        say("destroy_process_group returned; the worker returns; threads alive: "
            + ", ".join(sorted(t.name for t in threading.enumerate())))


def _ranks_report(context, out_dir: Path, started: float, status: list[str]) -> str:
    """What each rank said (`_progress`), in seconds since the test spawned them, and the stacks
    its threads were in (`_stopped_rank_worker`), after the status taken by the caller."""
    parts = list(status)
    for rank in range(len(context.processes)):
        parts.append(f"--- rank {rank} progress (seconds since the spawn) ---")
        try:
            for line in (out_dir / f"progress{rank}").read_text().splitlines():
                stamp, _, rest = line.partition(" ")
                try:
                    parts.append(f"+{float(stamp) - started:7.2f}s {rest}")
                except ValueError:
                    parts.append(line)
        except OSError:
            parts.append("(no progress file: the worker function never started)")
        parts.append(f"--- rank {rank} stacks ---")
        try:
            parts.append((out_dir / f"stacks{rank}").read_text().strip() or "(none dumped)")
        except OSError:
            parts.append("(no stacks file)")
    return "\n".join(parts)


def test_a_stopped_rank_and_a_live_one_enter_no_gather_and_both_finish(tmp_path):
    """Rank 0's sink fails at its second block, so its capture stops; rank 1's goes on. Both were
    given a replica group with the check due every second step. Before lane Z1 the check was an
    `all_gather` that a stopped rank had to keep entering (`_gather_and_drop`), or rank 1 waited
    there; now neither rank enters a gather, and rank 1 writes its own observation on each
    scheduled step. Rewritten by lane Z1 from `test_a_stopped_rank_keeps_entering_the_drift_checks_gather`,
    whose premise (a scheduled gather) is gone; the diagnostics are kept."""
    dist = pytest.importorskip("torch.distributed")
    if not dist.is_available():
        pytest.skip("needs torch.distributed")
    import os
    import signal

    import torch.multiprocessing as mp

    def status(context) -> list[str]:
        return [
            f"rank {rank}: pid {p.pid}, alive {p.is_alive()}, exit code {p.exitcode}, "
            f"done file {'written' if (tmp_path / f'done{rank}').exists() else 'not written'}"
            for rank, p in enumerate(context.processes)
        ]

    started = time.time()
    context = mp.start_processes(_stopped_rank_worker, args=(str(tmp_path / "store"), str(tmp_path)), nprocs=2,
                                 join=False, start_method="spawn")
    try:
        while not context.join(timeout=0.5):
            if time.time() - started > STOPPED_RANK_LIMIT:
                break
    except Exception as error:  # a rank raised or died: its traceback, with where each rank was
        pytest.fail(f"{error}\n{_ranks_report(context, tmp_path, started, status(context))}")
    if not all(p.exitcode is not None for p in context.processes):
        seen = status(context)
        for process in context.processes:
            if process.is_alive() and hasattr(signal, "SIGUSR1"):
                try:
                    os.kill(process.pid, signal.SIGUSR1)  # each thread's stack, to its stacks file
                except OSError:
                    pass
        time.sleep(1.0)
        report = _ranks_report(context, tmp_path, started, seen)
        for process in context.processes:
            process.terminate()
        pytest.fail(f"a rank had not finished {STOPPED_RANK_LIMIT:g} s after the spawn; where each rank was:\n"
                    f"{report}")
    for rank in (0, 1):  # neither rank entered a gather, the stopped one included
        said = (tmp_path / f"progress{rank}").read_text()
        assert "gather 1 entered" not in said, said
        assert "step 7 done" in said, said
    assert "disk gone" in (tmp_path / "done0").read_text() and (tmp_path / "done1").read_text() == "None"
    records = [json.loads(line) for line in (tmp_path / "rank1.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == list(range(8))
    assert [r["step"] for r in records if "replica" in r] == [1, 3, 5, 7]
    assert not any("replica_spread" in r for r in records)
    assert {r["replica"]["group"] == [0, 1] for r in records if "replica" in r} == {True}


def _scaled_run(monkeypatch, stop: bool) -> tuple[int, int]:
    """Four iterations under a GradScaler, the second with an inf gradient (the scaler skips that
    step), on a session with a drift-check group (its gather faked): where the session's step count
    and its gathers end up. The group is a stand-in whose ranks cannot be read, so it gets no
    observation either."""
    gathers = [0]

    def fake(params, group, *, projection, device):
        gathers[0] += 1
        n = len(params)
        return torch.zeros(n, 3, dtype=torch.float64), torch.zeros(n, dtype=torch.float64), [None] * n

    monkeypatch.setattr(capture, "_spread_and_unread", fake)
    torch.manual_seed(0)
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, scaler=scaler,
                                   replica_group=object(), replica_every=1)
        if stop:
            session._stop(RuntimeError("stopped for the test"))
        for i in range(4):
            opt.zero_grad()
            scaler.scale(model(torch.ones(2, 4)).sum()).backward()
            if i == 1:
                model.weight.grad.fill_(float("inf"))
            scaler.step(opt)
            scaler.update()
        steps = session._next_step
        session.close()
    return steps, gathers[0]


def test_under_a_scaler_neither_a_live_nor_a_stopped_rank_gathers_on_its_own(monkeypatch):
    """A step the scaler skipped ends a live session's step at `scaler.update()`, and the live
    session counts all four. Before lane Z1 a stopped rank had to count them too, or its scheduled
    gather fell a step behind the other ranks'; with no scheduled gather (SDK-22) neither enters
    one, and a stopped rank's hooks are off like any stopped session's. Rewritten by lane Z1 from
    `test_a_stopped_rank_counts_the_steps_a_scaler_ends_as_a_live_one_does`."""
    assert _scaled_run(monkeypatch, stop=False) == (4, 0)
    assert _scaled_run(monkeypatch, stop=True)[1] == 0


# --- C03's trigger, decided by the author: the queue sized in steps, about 400, floor 2 rings -----


@pytest.mark.parametrize(("every", "rings", "blocks"), [
    (1, 400, 400), (3, 134, 268), (50, 8, 16), (100, 4, 8), (200, 2, 4), (1000, 2, 4),
])
def test_the_writer_queue_holds_about_400_steps_with_a_floor_of_two_rings(every, rings, blocks):
    assert capture._queue_rings(every) == rings and capture._queue_blocks(every) == blocks
    session = tensorquill.init(nn.Linear(2, 2), sink=tensorquill.MemorySink(), every=every, auto_step=False)
    assert session._queue.maxsize == blocks
    session.close()


def test_the_stop_warning_names_the_real_capacity(monkeypatch):
    monkeypatch.setattr(capture, "QUEUE_STEPS", 6)  # 2 rings of 3 steps: 4 blocks
    sink = StuckSink()
    session = tensorquill.init(nn.Linear(2, 2), sink=sink, every=3, auto_step=False)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        for _ in range(30):
            session.step()
    sink.release.set()
    session.close()
    assert "4 blocks (6 steps) behind" in str(session.writer_error)
    assert len([w for w in said if "TensorQuill" in str(w.message)]) == 1


def test_close_at_the_two_ring_floor_waits_for_a_slow_but_working_writer(tmp_path):
    """At every=200 the queue holds 2 rings, 4 blocks, and here it is full when `close()` flushes the
    step kept back. A writer that is slow but working gets until the close's deadline: every step is
    written and the end marker is left, as for any run that closed normally."""
    path = tmp_path / "floor.rank0.jsonl"
    release = threading.Event()

    class Slow(tensorquill.JsonlSink):
        def write(self, records):
            release.wait(DEADLINE)
            super().write(records)

    session = tensorquill.init(nn.Linear(2, 2), sink=Slow(path), run_id="floor", every=200, auto_step=False)
    for _ in range(600):  # 3 rings: one block in the write, 4 queued, the newest step kept back
        session.step()
    assert session._queue.full() and not session._stopped
    threading.Timer(0.5, release.set).start()
    session.close()
    assert session.writer_error is None
    assert [json.loads(line)["step"] for line in path.read_text().splitlines()] == list(range(600))
    assert (tmp_path / "floor.rank0.end.json").exists()


def test_an_exception_part_way_through_a_flush_stops_capture_and_later_steps_run(monkeypatch):
    """Lane U5 saw every step after one raise inside `_flush` raise `IndexError`: the ring's lists were
    left longer than the ring. A flush that raises now stops capture, which clears the ring."""
    real = capture._scalars_gather
    calls = [0]

    def once(rows, moves):
        calls[0] += 1
        if calls[0] == 3:  # in the second flush (each flush gathers two lists of scalars)
            raise RuntimeError("device lost for a moment")
        return real(rows, moves)

    monkeypatch.setattr(capture, "_scalars_gather", once)
    without, _ = _train_plain(None, steps=12)
    sink = tensorquill.MemorySink()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        with_tq, session = _train_plain(sink, steps=12, every=2)
    assert torch.equal(without, with_tq)
    assert "device lost" in str(session.writer_error)
    told = [str(w.message) for w in said if "TensorQuill" in str(w.message)]
    assert len(told) == 1 and "moving a block of steps off the device raised" in told[0]
    steps = [r["step"] for r in sink.records]
    assert steps and steps == list(range(len(steps))) and len(steps) < 12  # an unbroken run, then nothing


def test_a_raise_releasing_the_held_step_stops_capture_and_no_step_raises(monkeypatch):
    """AUDIT A-5: `_commit` handed the step kept back when the ring last filled (`_release_held`) to the writer
    with no guard, so a transfer error there raised out of the user's `optimizer.step()` and capture went on.
    It now stops capture with one warning, as a flush that raises does."""
    def failing(self):
        raise RuntimeError("device lost at the transfer")

    monkeypatch.setattr(capture.Session, "_release_held", failing)
    without, _ = _train_plain(None, steps=8)
    sink = tensorquill.MemorySink()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        with_tq, session = _train_plain(sink, steps=8, every=2)  # raises here before the fix
    assert torch.equal(without, with_tq)
    assert session._stopped and "device lost" in str(session.writer_error)
    told = [str(w.message) for w in said if "TensorQuill" in str(w.message)]
    assert len(told) == 1 and "device lost at the transfer" in told[0]
    steps = [r["step"] for r in sink.records]
    assert steps == list(range(len(steps))) and len(steps) < 8  # an unbroken run, then nothing


# ==== Lane AR-7, item A: the stop's warning =======================================================
# Lane AR-7, item A: the stop's warning says what the records file holds, for each cause of the stop.
#
# Before, `_stop` said for every cause that "the steps already handed to the writer are written, no
# later step is". After a sink failure that is not so: the writer passes over every block queued
# after the write that raised (`_drain`), so steps handed to the writer are lost. Each cause is held
# here to what the file contains after it:
#
# - the sink raised on the writer thread: the file ends at the last write that returned, and the
#   steps still queued are passed over;
# - the sink's close raised at `close()` (a stream's close too): every write had returned;
# - the writer fell a full queue behind: what was queued is still written as the sink takes it;
# - the writer had not finished at `close()`: what it was handed is written only as far as it gets.
#
# No server binary.


# The clause every cause's text shares, which other tests pin.
SHARED = ("no later step is written, nor a scalar still pending, and the records file gets no end marker: once the "
          "writer has ended, <name>.stop.json beside it says capture stopped, with the reason and the step, so the file "
          "reads as stopped, not as closed. The cause is session.writer_error.")


PASSED_OVER = ("Training goes on and does not wait; the records written before that are kept, the steps still "
               "queued for the writer are passed over, " + SHARED)


STILL_WRITTEN = ("Training goes on and does not wait; the steps already handed to the writer are still written "
                 "while the sink takes them, " + SHARED)


UNFINISHED = ("Training goes on and does not wait; the writer has not finished, so the steps already handed to "
              "it are written only as far as it gets before the process ends, " + SHARED)


OLD = "the steps already handed to the writer are written, no later step is"


def _told(caught) -> list[str]:
    return [str(w.message) for w in caught if "TensorQuill" in str(w.message)]


def _steps(path: Path) -> list[int]:
    return [json.loads(line)["step"] for line in path.read_text().splitlines() if line.strip()
            and json.loads(line).get("record") != "scalars"]


def _train(model: nn.Module, opt: torch.optim.Optimizer, n: int) -> None:
    for _ in range(n):
        opt.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        opt.step()


class HeldFailingJsonl(tensorquill.JsonlSink):
    """`good` writes, then one that waits for `gate` and raises."""

    def __init__(self, path: Path, good: int) -> None:
        super().__init__(path)
        self.good = good
        self.gate = threading.Event()
        self.waiting = threading.Event()

    def write(self, records):
        if self.good <= 0:
            self.waiting.set()
            self.gate.wait(DEADLINE)
            raise OSError("disk gone")
        self.good -= 1
        super().write(records)


def test_after_a_sink_failure_the_warning_says_the_queued_steps_are_passed_over_as_the_file_shows(tmp_path):
    """Steps 3 to 9 are handed to the writer while its fourth write is held; that write raises, the
    writer passes over the rest, and the file holds 0, 1 and 2. The warning must not say that the
    steps handed to the writer are written."""
    path = tmp_path / "run.rank0.jsonl"
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sink = HeldFailingJsonl(path, good=3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=sink, run_id="run", every=1, heartbeat_seconds=None,
                                   stack_seconds=None)
        _train(model, opt, 10)
        assert sink.waiting.wait(DEADLINE)
        handed_after = session._queue.qsize()
        assert handed_after >= 5  # steps after 3 are queued for the writer, which holds step 3's write
        sink.gate.set()
        deadline = time.monotonic() + DEADLINE
        while session._error is None and time.monotonic() < deadline:
            time.sleep(0.01)
        while not session._queue.empty() and time.monotonic() < deadline:
            time.sleep(0.01)  # the writer passes over what was queued after the failing write
        session.close()
    assert _steps(path) == [0, 1, 2]
    told = _told(caught)
    assert told == [f"TensorQuill stopped capturing for this session: its sink raised OSError: disk gone. "
                    f"{PASSED_OVER}"]
    assert OLD not in told[0]


def test_a_writer_behind_still_writes_what_was_queued_and_says_so(monkeypatch):
    """The writer fell a full queue behind: the blocks queued before the stop are written once the sink
    returns, as the warning says."""
    monkeypatch.setattr(capture, "QUEUE_STEPS", 2)
    release = threading.Event()

    class Slow(tensorquill.MemorySink):
        def write(self, records):
            release.wait(DEADLINE)
            super().write(records)

    sink = Slow()
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None, stack_seconds=None)
        deadline = time.monotonic() + DEADLINE
        while not session._stopped and time.monotonic() < deadline:
            _train(model, opt, 1)
        assert session._stopped
        handed = session._next_step - 1  # the step whose block did not fit is not among them
        release.set()
        session.close()
    written = [r["step"] for r in sink.records]
    assert written and written == list(range(len(written))) and len(written) < handed + 1
    told = _told(caught)
    assert len(told) == 1 and told[0].endswith(STILL_WRITTEN), told
    assert "behind training" in told[0]


def test_a_writer_unfinished_at_close_says_its_steps_are_written_only_as_far_as_it_gets(monkeypatch, tmp_path):
    monkeypatch.setattr(capture, "CLOSE_SECONDS", 0.3)
    path = tmp_path / "slow.rank0.jsonl"
    release = threading.Event()

    class Slow(tensorquill.JsonlSink):
        def write(self, records):
            release.wait(DEADLINE)
            super().write(records)

    session = tensorquill.init(nn.Linear(2, 2), sink=Slow(path), run_id="slow", every=50, auto_step=False,
                               heartbeat_seconds=None, stack_seconds=None)
    session.step()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session.close()
    release.set()
    told = _told(caught)
    assert len(told) == 1 and told[0].endswith(UNFINISHED), told
    assert "had not finished" in told[0]


def test_a_sink_whose_close_raises_says_what_was_written_is_kept(tmp_path):
    path = tmp_path / "shut.rank0.jsonl"

    class FailingClose(tensorquill.JsonlSink):
        def close(self):
            super().close()
            raise OSError("close failed")

    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=FailingClose(path), run_id="shut", every=1, heartbeat_seconds=None,
                                   stack_seconds=None)
        _train(model, opt, 4)
        session.close()
    assert _steps(path) == [0, 1, 2, 3]
    told = _told(caught)
    assert told == [f"TensorQuill stopped capturing for this session: close failed. {PASSED_OVER}"]


@pytest.mark.parametrize("text", [PASSED_OVER, STILL_WRITTEN, UNFINISHED])
def test_every_cause_s_text_shares_the_clause_other_tests_pin(text):
    assert text.endswith(SHARED)
    assert "nor a scalar still pending" in text


# ==== A stopped session is freed ==================================================================
# A session that stopped on a writer error is freed when its caller lets go of it, like any other.
#
# Found on Nov 20, 2026, while looking into an abort at process exit in CI (`73eac65`; that abort
# is not explained and this is not shown to be its cause). The error a stopped session keeps as
# `writer_error` held its traceback, whose frame of the writer thread held the session: a reference
# cycle. The session then outlived its last reference until a garbage collection, and with it the
# `replica_group` it was given, after the job had called `destroy_process_group`. The error is now
# kept without its traceback, as `flight.py` keeps a sender's, and a closed session lets go of its
# process group.


def _train_and_close(session_of, steps: int = 8):
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = session_of(model)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        for _ in range(steps):
            model(torch.ones(2, 4)).sum().backward()
            optimizer.step()
            optimizer.zero_grad()
        session.close()
    return session


@pytest.fixture
def no_collector():
    """With the collector off, only reference counts free an object: a cycle keeps it."""
    was = gc.isenabled()
    gc.collect()
    gc.disable()
    yield
    if was:
        gc.enable()


@pytest.mark.parametrize("sink", ["jsonl", "memory"])
def test_a_session_stopped_by_its_writer_is_freed_without_a_collection(tmp_path, no_collector, sink):
    def stopped(model):
        made = FailingJsonl(tmp_path / "run.jsonl", good=1) if sink == "jsonl" else FailingSink()
        return tensorquill.init(model, run_id="r1", sink=made, every=1)

    session = _train_and_close(stopped)
    assert session._stopped
    error = session.writer_error
    assert isinstance(error, OSError) and str(error) == "disk gone"
    assert error.__traceback__ is None  # fail-before: the writer thread's frames, which hold the session
    gone = weakref.ref(session)
    del session
    assert gone() is None  # fail-before: alive until a collection


def test_a_session_that_closed_normally_is_freed_as_before(tmp_path, no_collector):
    session = _train_and_close(lambda model: tensorquill.init(model, run_id="r1", sink=tensorquill.JsonlSink(tmp_path / "run.jsonl"),
                                                    every=1))
    assert not session._stopped and session.writer_error is None
    gone = weakref.ref(session)
    del session
    assert gone() is None


@pytest.mark.parametrize("failing", [False, True])
def test_a_closed_session_lets_go_of_its_process_group(tmp_path, failing):
    dist = pytest.importorskip("torch.distributed")
    if not dist.is_available():
        pytest.skip("needs torch.distributed")
    from datetime import timedelta

    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.FileStore(str(tmp_path / "store"), 1),
                            timeout=timedelta(seconds=60))
    try:
        group = dist.group.WORLD

        def with_group(model):
            sink = FailingJsonl(tmp_path / "run.jsonl", good=1) if failing else tensorquill.JsonlSink(tmp_path / "run.jsonl")
            return tensorquill.init(model, run_id="r1", sink=sink, every=1, replica_group=group, replica_every=2)

        session = _train_and_close(with_group)
        assert session._stopped is failing
        assert session._replica_group is None  # fail-before: still the group
        session.record_replica_spread()  # a closed session's call still does nothing and raises nothing
    finally:
        dist.destroy_process_group()
