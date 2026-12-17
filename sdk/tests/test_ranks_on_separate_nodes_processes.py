"""Ranks on separate nodes, as real processes: two CPU ranks of a model sharded by FSDP2 over Gloo, each started with
the environment of a node of its own (local rank 0 on both), `tensorquill.init` given no run ID
(`separate_nodes_worker.py`). They stand in for two nodes until a run on two machines is made: both processes run on
this host, over its loopback, with one clock.

Each rank writes to one folder both share, or to a folder of its own and sends to one server. FSDP2 trains on the CPU
from PyTorch 2.7 on, so every row skips on the 2.6 floor; the readers' rules are held there by
`test_ranks_on_separate_nodes.py`'s built records. The rows with a server need the server binary and pyarrow; they run
in CI's server job, where such a skip fails.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import tensorquill  # noqa: E402
from tensorquill import evidence as ev  # noqa: E402
from tensorquill import evidence_whole  # noqa: E402

from _judge_harness import HAS_BINARY, HAS_PYARROW  # noqa: E402
from _ports import communicate, with_a_port  # noqa: E402
from test_whole_norms_ranks import needs_cpu_fsdp2  # noqa: E402

pytestmark = needs_cpu_fsdp2

HERE = Path(__file__).resolve().parent
WORKER = HERE / "separate_nodes_worker.py"
STEPS = 6
TIMEOUT = 180


def _env(**extra: str) -> dict[str, str]:
    """This process's environment without its TensorQuill settings, with this tree's package and the tests' folder
    first on the path."""
    source = str(Path(tensorquill.__file__).resolve().parents[1])
    env = {k: v for k, v in os.environ.items() if not k.startswith("TENSORQUILL")}
    env["PYTHONPATH"] = os.pathsep.join([source, str(HERE), *filter(None, [os.environ.get("PYTHONPATH")])])
    env.update(extra)
    return env


def _two_nodes(out: Path, case: dict, *, folders, endpoints=None, look=None) -> list[str]:
    """Both ranks run to their end, each with the environment of a node of its own; `folders` is each rank's
    TENSORQUILL_DIR and `endpoints` each sending rank's TENSORQUILL_ENDPOINT. `look` is called while they run, until
    they end. The ranks start again on a new port when another process took the store's (`_ports`)."""

    def attempt(port: int) -> list[str]:
        procs = []
        for rank in (0, 1):
            env = _env(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK="0", LOCAL_WORLD_SIZE="1", GROUP_RANK=str(rank),
                       MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), TENSORQUILL_DIR=str(folders[rank]))
            env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
            if (endpoints or {}).get(rank):
                env["TENSORQUILL_ENDPOINT"] = endpoints[rank]
            procs.append(subprocess.Popen([sys.executable, str(WORKER), json.dumps(case), str(out)], env=env, cwd=out,
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
        if look is not None:
            while any(proc.poll() is None for proc in procs):
                look()
        said = communicate(procs, TIMEOUT)
        assert [proc.returncode for proc in procs] == [0, 0], "\n".join(said)
        return said

    return with_a_port(attempt, folders=folders)


def _session(out: Path, rank: int) -> dict:
    return json.loads((out / f"rank{rank}.json").read_text())


def _records(folder: Path, run: str, rank: int) -> list[dict]:
    return ev.load_records(folder / f"{run}.rank{rank}.jsonl", all_attempts=True)


def test_two_nodes_of_one_process_each_write_global_ranks_under_rank_0s_run_id_to_one_folder(tmp_path):
    shared = tmp_path / "shared"
    looks: list[dict] = []

    def look() -> None:
        view = ev.all_ranks_evidence(shared) if shared.is_dir() else {}
        if "records_folder" in view:  # before the first records file the folder is read as an empty store's
            looks.append(view)
        time.sleep(0.02)

    said = _two_nodes(tmp_path, {"delay": {"0": 0.1, "1": 0.1}}, folders=[shared, shared], look=look)
    sessions = [_session(tmp_path, rank) for rank in (0, 1)]
    run = sessions[0]["run_id"]
    assert [s["rank"] for s in sessions] == [0, 1] and [s["group_rank"] for s in sessions] == [0, 1], said
    assert sessions[1]["run_id"] == run
    assert sorted(p.name for p in shared.glob("*.jsonl")) == [f"{run}.rank0.jsonl", f"{run}.rank1.jsonl"]
    records = {rank: _records(shared, run, rank) for rank in (0, 1)}
    assert {r["rank"] for r in records[1]} == {1} and records[1][0]["slices"]["rank"] == 1
    view = ev.all_ranks_evidence(shared)
    assert view["run_id"] == run and view["judged_ranks"] == [0, 1] and view["unknown_ranks"] == []
    block = view[evidence_whole.WHOLE_CHECK]
    (group,) = block["groups"]
    assert group["ranks"] == [0, 1] and group["step"] == STEPS - 1 and block["not_checked"] == []
    last = next(e for e in ev.whole_series(records)["steps"] if e["step"] == STEPS - 1)
    assert group["params"] == {name: {"grad_norm": item["grad_norm"]} for name, item in last["groups"][0]["params"].items()}
    # The reader looked while both ranks appended: every look read one run, and every whole value it made was of a
    # step both ranks had written.
    assert looks, said
    for seen in looks:
        assert seen["run_id"] == run and "rank_collision" not in seen["ranks_by_state"]
        for made in (seen.get(evidence_whole.WHOLE_CHECK) or {}).get("groups") or ():
            if made["step"] is not None:
                assert made["params"]["a.weight"]["grad_norm"] == next(
                    e for e in ev.whole_series(records)["steps"] if e["step"] == made["step"]
                )["groups"][0]["params"]["a.weight"]["grad_norm"]


def test_one_rank_closes_while_the_other_still_writes_and_its_later_steps_are_not_checked(tmp_path):
    shared = tmp_path / "shared"
    _two_nodes(tmp_path, {"close_at": {"0": 2}}, folders=[shared, shared])
    run = _session(tmp_path, 0)["run_id"]
    assert max(r["step"] for r in _records(shared, run, 0)) == 2
    assert max(r["step"] for r in _records(shared, run, 1)) == STEPS - 1
    block = ev.all_ranks_evidence(shared)[evidence_whole.WHOLE_CHECK]
    assert block["groups"][0]["step"] == 2
    [ended] = block["not_checked"]
    assert (ended["why"], ended["ranks"], ended["step"]) == ("no_record", [0], STEPS - 1)
    assert "rank 0 ended at step 2" in ended["reason"]


def _until(done, what: str, timeout: float = 90.0):
    deadline = time.monotonic() + timeout
    while True:
        found = done()
        if found:
            return found
        assert time.monotonic() < deadline, f"no {what} within {timeout:g} s"
        time.sleep(0.2)


def _whole_through(folder: Path, step: int):
    """The store's all-ranks view once the judge's whole values reach `step`, else None."""
    view = ev.all_ranks_evidence(folder) if folder.is_dir() else {}
    groups = (view.get(evidence_whole.WHOLE_CHECK) or {}).get("groups") or []
    return view if groups and groups[0]["step"] == step else None



def test_clip_grad_norm_under_fsdp2_is_the_jobs_total_and_is_recorded_marked_so(tmp_path):
    """`torch.nn.utils.clip_grad_norm_` on FSDP2's gradients returns the job's total, a DTensor placed `Replicate`
    whose value is the same on every rank (read with PyTorch 2.11 and 2.15), while each rank's own `grad_norm` is
    over its slices: the records say so, and the evidence calls it the job's value."""
    shared = tmp_path / "shared"
    _two_nodes(tmp_path, {"clip": True}, folders=[shared, shared])
    run = _session(tmp_path, 0)["run_id"]
    records = {rank: _records(shared, run, rank) for rank in (0, 1)}
    series = ev.whole_series(records)
    assert [entry["step"] for entry in series["steps"]] == list(range(STEPS))
    for entry in series["steps"]:
        (group,) = entry["groups"]
        rows = [next(r for r in records[rank] if r["step"] == entry["step"]) for rank in (0, 1)]
        assert rows[0]["clip_grad_norm"] == rows[1]["clip_grad_norm"]
        assert group["grad_norm"]["whole"] == pytest.approx(rows[0]["clip_grad_norm"], rel=1e-5)
        assert [r.get("clip_grad_norm_whole") for r in rows] == [True, True]
    assert "clip_grad_norm is the job's total" in ev.build_evidence(records[1])["slices"]["words"]


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed")
@pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")
def test_two_nodes_writing_folders_of_their_own_and_sending_to_one_server_give_the_shared_folders_whole_values(
        tmp_path):
    """Rank 1 sleeps after each step, so its rows reach the server later than rank 0's; FSDP2's collectives keep the
    ranks' steps together. Each step clips, so every record carries `clip_grad_norm_whole`, which the store gives
    back as each node's file holds it."""
    from _judge_harness import JudgedServer

    store = tmp_path / "store"
    server = JudgedServer(store)
    folders = [tmp_path / "node0", tmp_path / "node1"]
    try:
        _two_nodes(tmp_path, {"delay": {"1": 0.1}, "clip": True}, folders=folders,
                   endpoints={0: server.endpoint, 1: server.endpoint})
        run = _session(tmp_path, 0)["run_id"]
        assert _session(tmp_path, 1)["run_id"] == run
        folder = store / "runs" / run
        view = _until(lambda: _whole_through(folder, STEPS - 1), "whole values through the last step")
    finally:
        assert server.terminate() == 0
    assert [p.name for p in (store / "runs").iterdir()] == [run]
    assert sorted(p.name for p in folder.glob("rank=*")) == ["rank=0", "rank=1"]
    block = view[evidence_whole.WHOLE_CHECK]
    assert block["groups"][0]["ranks"] == [0, 1] and block["not_checked"] == []
    shared = tmp_path / "shared"
    shared.mkdir()
    for node in folders:
        for path in node.iterdir():
            shutil.copy2(path, shared / path.name)
    assert ev.all_ranks_evidence(shared)[evidence_whole.WHOLE_CHECK] == block
    every = ev.whole_series({rank: _records(folders[rank], run, rank) for rank in (0, 1)})
    assert evidence_whole.whole_norms(folder)["steps"] == every["steps"]
    assert [entry["step"] for entry in every["steps"]] == list(range(STEPS))
    for rank in (0, 1):
        sent = [(r["step"], r["clip_grad_norm"], r["clip_grad_norm_whole"]) for r in _records(folders[rank], run, rank)]
        stored = [(r["step"], r["clip_grad_norm"], r.get("clip_grad_norm_whole"))
                  for r in ev.load_records(folder, rank=rank, all_attempts=True)]
        assert stored == sent and [whole for _, _, whole in sent] == [True] * STEPS


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed")
@pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")
def test_the_server_restarting_during_the_run_leaves_steps_not_stored_unchecked_until_the_senders_deliver_them(
        tmp_path):
    """Both ranks send to one server, which is stopped once the judge has whole values for a step and started again on
    the same store and port a second later, while the ranks still train (a step every 1.5 s). While it is down the
    store's whole values go no further than the newest step both ranks stored, before the last, and the store holds no
    word of the steps not yet sent, so no rank can be named against them: what its view says of them is the run's
    state, unknown because the server stopped (no new steps are stored). Once it is up, each rank's sender delivers
    the rest, in order and none twice, the run no longer reads stopped, and the whole values reach the last step with
    nothing left not checked."""
    from _judge_harness import JudgedServer

    store = tmp_path / "store"
    servers = [JudgedServer(store, 0, "--flush-steps", "1")]
    folders = [tmp_path / "node0", tmp_path / "node1"]
    seen: dict = {}

    def look():
        runs = store / "runs"
        if "down" not in seen:
            folder = next(runs.iterdir(), None) if runs.is_dir() else None
            view = ev.all_ranks_evidence(folder) if folder is not None else {}
            groups = (view.get(evidence_whole.WHOLE_CHECK) or {}).get("groups") or []
            if groups and groups[0]["step"] is not None:
                assert servers[0].terminate() == 0
                seen["down"], seen["folder"] = time.monotonic(), folder
                seen["view"] = ev.all_ranks_evidence(folder)
                seen["stored"] = {rank: [r["step"] for r in ev.load_records(folder, rank=rank, all_attempts=True)]
                                  for rank in (0, 1)}
        elif len(servers) == 1 and time.monotonic() - seen["down"] > 1.0:
            servers.append(JudgedServer(store, servers[0].port, "--flush-steps", "1"))
        time.sleep(0.1)

    try:
        _two_nodes(tmp_path, {"delay": {"0": 1.5, "1": 1.5}}, folders=folders,
                   endpoints={0: servers[0].endpoint, 1: servers[0].endpoint}, look=look)
        run = _session(tmp_path, 0)["run_id"]
        folder = store / "runs" / run
        later = _until(lambda: _whole_through(folder, STEPS - 1), "whole values through the last step after the restart")
    finally:
        statuses = [server.terminate() for server in servers if server.process.poll() is None]
    assert len(servers) == 2 and statuses == [0] and seen["folder"] == folder
    newest = min(max(steps, default=-1) for steps in seen["stored"].values())
    assert all(steps == list(range(len(steps))) for steps in seen["stored"].values())
    assert seen["view"][evidence_whole.WHOLE_CHECK]["groups"][0]["step"] <= newest < STEPS - 1
    assert seen["view"]["run_state"]["state"] == "unknown"
    assert "server_stopped" in [reason["code"] for reason in seen["view"]["run_state"]["reasons"]]
    assert "server_stopped" not in [reason["code"] for reason in later["run_state"]["reasons"]]
    assert later[evidence_whole.WHOLE_CHECK]["not_checked"] == []
    assert later[evidence_whole.WHOLE_CHECK]["groups"][0]["ranks"] == [0, 1]
    for rank in (0, 1):
        sent = [(r["step"], r.get("grad_norm")) for r in _records(folders[rank], run, rank)]
        stored = [(r["step"], r.get("grad_norm")) for r in ev.load_records(folder, rank=rank, all_attempts=True)]
        assert stored == sent and [step for step, _ in sent] == list(range(STEPS))


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed")
@pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")
def test_a_rank_whose_sender_was_down_is_named_until_its_records_are_sent_after_the_run(tmp_path):
    from _judge_harness import JudgedServer

    store = tmp_path / "store"
    server = JudgedServer(store)
    folders = [tmp_path / "node0", tmp_path / "node1"]
    try:
        _two_nodes(tmp_path, {}, folders=folders, endpoints={0: server.endpoint})
        run = _session(tmp_path, 0)["run_id"]
        folder = store / "runs" / run

        def rank_1_missing():
            view = ev.all_ranks_evidence(folder) if folder.is_dir() else {}
            block = view.get(evidence_whole.WHOLE_CHECK) or {}
            return view if any(e["why"] == "no_records" for e in block.get("not_checked") or ()) else None

        view = _until(rank_1_missing, "rank 1 named in the whole values")
        block = view[evidence_whole.WHOLE_CHECK]
        assert block["groups"][0]["step"] is None
        assert {(e["why"], tuple(e["ranks"])) for e in block["not_checked"]} == {("no_records", (1,))}
        assert view["unknown_ranks"] == [1] and view["never_reporting_ranks"] == [1]
        assert "Whole norms not checked" in ev.incident_summary(view)
        sent = subprocess.run([sys.executable, "-m", "tensorquill", "send", str(folders[1]), "--endpoint", server.endpoint],
                              env=_env(), capture_output=True, text=True, timeout=TIMEOUT)
        assert sent.returncode == 0, sent.stdout + sent.stderr
        later = _until(lambda: _whole_through(folder, STEPS - 1), "whole values once rank 1's records were sent")
    finally:
        assert server.terminate() == 0
    assert later[evidence_whole.WHOLE_CHECK]["not_checked"] == []
    assert later[evidence_whole.WHOLE_CHECK]["groups"][0]["ranks"] == [0, 1]
