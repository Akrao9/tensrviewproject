"""The run ID and launch exchanged between ranks through the launcher's store (lane AA1, items 2
and 3): the second read never runs on, or holds up, the writer thread (decision 2), and a restarted
torchrun job's exchange keys are scoped to its generation (L25). Each section names how its tests
failed before.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch

import tensorquill

from _ports import PortTaken, port_taken, with_a_port


needs_dist = pytest.mark.skipif(not torch.distributed.is_available(), reason="needs torch.distributed")


SCRUBBED = (
    "MLFLOW_RUN_ID", "TORCHELASTIC_RUN_ID", "SLURM_JOB_ID", "SLURM_STEP_ID", "RANK", "LOCAL_RANK", "WORLD_SIZE",
    "MASTER_ADDR", "MASTER_PORT", "TENSORQUILL_ENDPOINT", "TENSORQUILL_PROJECT", "TENSORQUILL_RUN_NAME",
    "MLFLOW_EXPERIMENT_NAME", "TORCHELASTIC_RESTART_COUNT", "GROUP_WORLD_SIZE", "LOCAL_WORLD_SIZE",
)




# =============================================================================================
# Item 2. The launch's second read never runs on, or holds up, the writer thread (decision 2).
#
# Before (on `2e2f4dc`): the writer thread made the read itself, waited for at most 5 s, before
# decoding the first block that carried an observation, so a store that hung or failed slowly
# held the writer, and `close()` waited with it. Now the read starts on a thread of its own at the
# end of the first step, and until it returns the records carry `launch: null` (unknown), never the
# launch `init` read, which the second read may replace.

import threading  # noqa: E402
import time  # noqa: E402
from datetime import timedelta  # noqa: E402

from torch import nn  # noqa: E402

from tensorquill import tracker as T  # noqa: E402


LAUNCH_KEY = "tensorquill/launch/0"


OLD, NEW = "a" * 32, "c" * 32


class GatedStore:
    """A store whose `check` waits on `gate` (a hang until it is set), then fails or answers."""

    timeout = timedelta(seconds=5)

    def __init__(self, value=NEW, fail=False, delay=None):
        self.gate = threading.Event()
        if delay is not None:
            threading.Timer(delay, self.gate.set).start()
        self.value, self.fail = value, fail
        self.threads: list[str] = []

    def check(self, keys):
        self.threads.append(threading.current_thread().name)
        self.gate.wait(30)
        if self.fail:
            raise RuntimeError("store down")
        return True

    def get(self, key):
        self.threads.append(threading.current_thread().name)
        return self.value.encode()


@pytest.fixture
def world1(tmp_path):
    dist = torch.distributed
    if not dist.is_available():
        pytest.skip("needs torch.distributed")
    if dist.is_initialized():
        pytest.skip("a process group is already initialized in this process")
    dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "store1"), 1), rank=0, world_size=1,
                            timeout=timedelta(seconds=15))
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


def _small():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2))


def _steps(session, model, opt, n):
    for _ in range(n):
        opt.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        opt.step()


def _as_rank_1(world1, store, monkeypatch, *, every=2):
    """A session on a rank other than 0, as `init` makes it there: `resolve_run` gives what that rank
    read at `init` (`OLD`, perhaps an earlier start's) and where the second read looks."""
    from tensorquill import capture as C

    model = _small()
    sink = tensorquill.MemorySink()
    run = T.RunInfo("aa1", "explicit", 1, OLD, (store, LAUNCH_KEY))
    monkeypatch.setattr(C, "resolve_run", lambda run_id=None: run)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, run_id="aa1", sink=sink, replica_group=world1, every=every, replica_every=2,
                                   heartbeat_seconds=None, stack_seconds=None)
    assert session.run.rank == 1
    return session, sink, model, torch.optim.SGD(model.parameters(), lr=0.1)


def _launches(sink):
    return [(r["step"], r["replica"]["launch"]) for r in sink.records if "replica" in r]


def _until(condition, seconds=10.0):
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return condition()


def test_a_store_that_hangs_holds_up_neither_the_writer_nor_close(world1, monkeypatch):
    store = GatedStore()
    try:
        session, sink, model, opt = _as_rank_1(world1, store, monkeypatch)
        _steps(session, model, opt, 40)
        began = time.monotonic()
        session.close()
        closed = time.monotonic() - began
        assert session.writer_error is None
        assert closed < 2.0, closed  # before: the writer waited 5 s for the read
        assert [s for s, _ in _launches(sink)] == list(range(1, 40, 2))
        assert all(launch is None for _, launch in _launches(sink)), _launches(sink)
        assert "tensorquill-launch" in store.threads and "MainThread" not in store.threads
    finally:
        store.gate.set()


def test_a_store_that_fails_gives_null_and_holds_up_nothing(world1, monkeypatch):
    store = GatedStore(fail=True, delay=1.5)  # a store that fails slowly, as one that times out does
    session, sink, model, opt = _as_rank_1(world1, store, monkeypatch)
    _steps(session, model, opt, 8)
    began = time.monotonic()
    session.close()
    assert time.monotonic() - began < 1.0
    assert _launches(sink) and all(launch is None for _, launch in _launches(sink))
    assert _until(lambda: session._launch_read.done.is_set(), 5.0) and session._launch_read.launch is None


def test_a_store_that_answers_late_gives_null_then_its_answer_never_the_launch_init_read(world1, monkeypatch):
    store = GatedStore()
    session, sink, model, opt = _as_rank_1(world1, store, monkeypatch)
    _steps(session, model, opt, 5)  # the newest step is held until the next one ends
    assert _until(lambda: len(sink.records) >= 4), len(sink.records)  # written while the read is out
    early = _launches(sink)
    assert early == [(1, None), (3, None)], early
    store.gate.set()
    assert session._launch_read.done.wait(5)
    _steps(session, model, opt, 4)
    session.close()
    assert _launches(sink)[2:] == [(5, NEW), (7, NEW)], _launches(sink)
    assert OLD not in {launch for _, launch in _launches(sink)}
    assert session.launch == NEW and session.launch_read_seconds is not None
    assert session.run.launch_source is None
    assert set(store.threads) == {"tensorquill-launch"}


def test_the_read_starts_at_the_end_of_the_first_step_not_at_init(world1, monkeypatch):
    store = GatedStore(delay=0.0)
    session, sink, model, opt = _as_rank_1(world1, store, monkeypatch)
    assert session.launch is None  # unknown until the second read returns, never what init read
    time.sleep(0.2)
    assert store.threads == []  # nothing read at init, nor before a step has ended: the reader is parked
    parked = [t for t in threading.enumerate() if t.name == "tensorquill-launch" and t.is_alive()]
    assert parked  # started at init, so the step that lets it go starts no thread
    _steps(session, model, opt, 1)
    assert _until(lambda: store.threads != [], 5.0)
    assert session._launch_read.done.wait(5)
    _steps(session, model, opt, 3)
    session.close()
    assert _launches(sink) == [(1, NEW), (3, NEW)]


def test_a_session_closed_before_any_step_lets_its_parked_reader_end_unread(world1, monkeypatch):
    store = GatedStore(delay=0.0)
    session, sink, model, opt = _as_rank_1(world1, store, monkeypatch)
    session.close()
    assert session._launch_read.done.wait(5) and store.threads == []


def test_rank_0_and_a_job_of_one_rank_read_nothing_again(world1):
    model = _small()
    sink = tensorquill.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, run_id="aa1", sink=sink, replica_group=world1, every=2, replica_every=2,
                                   heartbeat_seconds=None, stack_seconds=None)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    _steps(session, model, opt, 4)
    session.close()
    # A control (passes on `2e2f4dc` too): rank 0 writes its own nonce on every record from the first.
    assert session.run.launch_source is None
    assert _launches(sink) == [(1, session.run.launch), (3, session.run.launch)]


# =============================================================================================
# Item 3. L25: the exchange keys of a restarted torchrun job, scoped to its generation.
#
# The store is a real TCPStore that the test holds, as torchrun's agent holds its store across a
# restart of its workers; each rank of each start is a process of its own that connects to it, with
# the environment torchrun gives its workers, and runs `tracker._shared_run` on it. A start of the
# whole job under torchrun is not run (on this Mac a restarted torchrun job's second start hangs in
# gloo's `init_process_group`, with or without TensorQuill).
#
# The generation trusted: `TORCHELASTIC_RESTART_COUNT`, and only where `GROUP_WORLD_SIZE` is 1 (one
# agent, so one counter for every worker). Before (on the commit before this item): the restarted rank 1, arriving before
# the new rank 0, took the earlier start's run ID and launch at once.

_EXCHANGE_RANK = """
import datetime, json, os, sys, time, types
import torch.distributed as dist
from tensorquill import tracker as T

port, rank, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
plan = json.loads(sys.argv[4])
store = dist.TCPStore("127.0.0.1", port, is_master=False, timeout=datetime.timedelta(seconds=30))
fake = types.SimpleNamespace(get_world_size=lambda: 2,
                             distributed_c10d=types.SimpleNamespace(_get_default_store=lambda: store))
T.RUN_ID_WAIT_SECONDS = plan.get("wait", 20.0)
began = time.monotonic()
info = T._shared_run(fake, rank, None)
found = {"run_id": info.run_id, "launch": info.launch, "source": info.source,
         "seconds": time.monotonic() - began}
found["second"] = T.read_launch_again(info, 5.0)
with open(out, "w") as file:
    json.dump(found, file)
"""


def _agent_store():
    """The agent's store, listening, and its port: chosen again when another process took the port between its
    choice and the listen (`_ports`)."""
    def listen(port: int):
        try:
            return torch.distributed.TCPStore("127.0.0.1", port, is_master=True, wait_for_workers=False,
                                              timeout=timedelta(seconds=30)), port
        except RuntimeError as error:
            if port_taken(str(error)):
                raise PortTaken(str(error)) from None
            raise
    return with_a_port(listen)


def _start_rank(tmp_path, port, rank, restart, tag, plan=None, agents="1"):
    # One script file for each rank of each start. One file shared by every rank was rewritten while the
    # rank started just before was still opening it (CI on `aa27b8e`, Python 3.13: that rank ran an
    # empty file, exited 0 with no output and wrote no result).
    script = tmp_path / f"exchange_rank_{tag}_{rank}.py"
    script.write_text(_EXCHANGE_RANK)
    env = {k: v for k, v in os.environ.items() if k not in SCRUBBED}
    source = str(Path(tensorquill.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join([source, *filter(None, [os.environ.get("PYTHONPATH")])])
    env.update({"RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2"})
    if restart is not None:
        env["TORCHELASTIC_RESTART_COUNT"] = str(restart)
        env["TORCHELASTIC_MAX_RESTARTS"] = "3"
    if agents is not None:
        env["GROUP_WORLD_SIZE"] = agents
    out = tmp_path / f"{tag}-rank{rank}.json"
    proc = subprocess.Popen([sys.executable, str(script), str(port), str(rank), str(out), json.dumps(plan or {})],
                            cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc, out


def _finish(proc, out):
    log = proc.communicate(timeout=90)[0]
    assert out.exists(), log[-3000:]
    return json.loads(out.read_text())


def _one_start(tmp_path, port, restart, tag, *, first=1, delay=1.0, agents="1"):
    """One start of a two-rank job: rank `first` arrives, and the other `delay` seconds later."""
    a = _start_rank(tmp_path, port, first, restart, tag, agents=agents)
    time.sleep(delay)
    b = _start_rank(tmp_path, port, 1 - first, restart, tag, agents=agents)
    found = {first: _finish(*a), 1 - first: _finish(*b)}
    return found[0], found[1]


@needs_dist
def test_l25_a_restarted_rank_arriving_before_rank_0_takes_the_new_starts_run_id_and_launch(tmp_path):
    store, port = _agent_store()
    rank0, rank1 = _one_start(tmp_path, port, 0, "start0", first=0, delay=0.0)
    assert rank1["run_id"] == rank0["run_id"] and rank1["launch"] == rank0["launch"]
    # The restart: the store keeps the first start's entries; rank 1 is back first, a second ahead.
    new0, new1 = _one_start(tmp_path, port, 1, "start1", first=1, delay=1.0)
    assert new0["run_id"] != rank0["run_id"] and new0["launch"] != rank0["launch"]  # generated anew
    assert new1["run_id"] == new0["run_id"], (new1, new0, rank0)
    assert new1["launch"] == new0["launch"] and new1["second"] == new0["launch"]
    assert new1["seconds"] >= 0.5  # it waited for the new rank 0, as a rank of a first start does
    # And a second restart, the same way: each generation has keys of its own.
    last0, last1 = _one_start(tmp_path, port, 2, "start2", first=1, delay=1.0)
    assert last1["run_id"] == last0["run_id"] != new0["run_id"] and last1["launch"] == last0["launch"]


@needs_dist
def test_l25_generation_0_keeps_todays_keys_and_a_later_one_adds_its_own(tmp_path):
    store, port = _agent_store()
    _one_start(tmp_path, port, 0, "start0", first=0, delay=0.0)
    assert store.check(["tensorquill/run_id/0", "tensorquill/launch/0"])
    rank0, _ = _one_start(tmp_path, port, 1, "start1", first=0, delay=0.0)
    assert store.check(["tensorquill/restart/1/run_id/0", "tensorquill/restart/1/launch/0"])
    # Today's keys hold the new start's entry too, for a rank on an older TensorQuill.
    assert json.loads(store.get("tensorquill/run_id/0"))[0] == rank0["run_id"]
    assert store.get("tensorquill/launch/0").decode() == rank0["launch"]


@needs_dist
def test_l25_a_rank_0_on_an_older_sdk_in_a_restarted_start_is_still_read(tmp_path):
    # A control for the old rank 0 (passes on the commit before this item too): it writes today's key only, with no
    # launch and no mark that the keys are scoped. The new rank 1 takes it, as it always did, without
    # waiting for a scoped key that never comes.
    store, port = _agent_store()
    store.set("tensorquill/run_id/0", json.dumps(["old-rank-0", "generated"]))
    proc, out = _start_rank(tmp_path, port, 1, 1, "old0", plan={"wait": 20.0})
    found = _finish(proc, out)
    assert found["run_id"] == "old-rank-0" and found["launch"] is None and found["seconds"] < 5.0


@needs_dist
def test_l25_no_generation_is_trusted_with_several_agents(tmp_path):
    # Several agents (nodes) each count their own restarts, and one restarted for a membership change
    # does not count it, so the counts can differ between ranks of one start: today's keys, and the
    # restarted rank can still read the earlier start's entry (the documented limit).
    store, port = _agent_store()
    rank0, _ = _one_start(tmp_path, port, 0, "start0", first=0, delay=0.0, agents="2")
    _, stale1 = _one_start(tmp_path, port, 1, "start1", first=1, delay=1.0, agents="2")
    assert stale1["run_id"] == rank0["run_id"]  # the earlier start's, as before
    assert not store.check(["tensorquill/restart/1/run_id/0"])


def test_l25_the_generation_is_read_only_from_one_agents_restart_count(monkeypatch):
    for name in ("TORCHELASTIC_RESTART_COUNT", "GROUP_WORLD_SIZE", "WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    assert T.restart_generation(2) is None  # not under torchrun
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "3")
    assert T.restart_generation(2) is None  # agents unknown
    monkeypatch.setenv("GROUP_WORLD_SIZE", "2")
    assert T.restart_generation(2) is None  # several agents: counts can differ
    monkeypatch.setenv("GROUP_WORLD_SIZE", "1")
    assert T.restart_generation(2) is None  # no WORLD_SIZE: not torchrun's workers
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert T.restart_generation(2) == 3
    monkeypatch.setenv("WORLD_SIZE", "4")
    assert T.restart_generation(2) is None  # the process group is not the launcher's world
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "0")
    assert T.restart_generation(2) is None  # the first start keeps today's keys
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "x")
    assert T.restart_generation(2) is None


# =============================================================================================
# Item 5. L19: a declared `top_k` above `n_experts` refuses the router on the `indices=` path and on
# the routing-map path too, with C06's reason, as it already did on the default integer path and on
# the top-k-of-logits path. Before (on the commit before this item): both were counted, with `moe_top_k` 12.



