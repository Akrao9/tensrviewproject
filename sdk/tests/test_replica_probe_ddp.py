"""A probe on a model wrapped in `DistributedDataParallel` runs on the module inside it, so it issues no
collective and leaves the next ordinary training step as it would have been without it.

A forward through the DDP wrapper is not a plain forward: before it DDP broadcasts rank 0's buffers
(`_sync_buffers`, with `broadcast_buffers` at its default), and a forward made without gradients leaves
`require_forward_param_sync` False, so the next training forward makes no buffer broadcast. Shown here
through `tensorquill.init` at two Gloo ranks on the CPU (an Apple M1 Pro, macOS, PyTorch 2.15.0, Dec 1, 2026): with `init` given the
wrapper and `probe=` a fixed batch, the probe's step made one more collective than the same step without a
probe (a broadcast inside `optimizer.step()`, where the probe runs) and the next step one fewer.

Each case is two real processes over Gloo, `replica_probe_ddp_worker.py`, under a deadline that ends every
process; the arms are compared step by step: each step's loss, its count of collectives and the count inside
`optimizer.step()`, and after the step that follows the first probe every parameter, buffer, gradient and
optimizer state and the CPU, `random` and NumPy generator states, bitwise.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

WORKER = Path(__file__).with_name("replica_probe_ddp_worker.py")
DEADLINE = 90.0  # seconds; a case takes a few
PORT_TAKEN = "failed to listen on any local network address"  # PyTorch's TCPStore, when the port is in use


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def run_ranks(out: Path, *args: str, world: int = 2, worker: Path = WORKER) -> dict:
    """Every rank of one case, the port chosen again (three times at most) when another process took it
    between `_free_port` and rank 0's listen. Every process is ended before this returns."""
    for last in (False, False, True):
        run = _run_once(out, list(args), world, worker)
        log = out / "rank0.log"
        if last or not (log.exists() and PORT_TAKEN in log.read_text(errors="replace")):
            return run
        shutil.rmtree(out)
    raise AssertionError("unreachable")


def _run_once(out: Path, args: list[str], world: int, worker: Path) -> dict:
    out.mkdir(parents=True)
    port = _free_port()
    source = str(Path(__file__).resolve().parents[1] / "src")
    procs, logs = [], []
    for rank in range(world):
        env = dict(
            os.environ, RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world), MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(port), OMP_NUM_THREADS="1",
            PYTHONPATH=os.pathsep.join(filter(None, [source, os.environ.get("PYTHONPATH")])),
        )
        log = (out / f"rank{rank}.log").open("w")
        logs.append(log)
        procs.append(subprocess.Popen([sys.executable, "-W", "error::RuntimeWarning", str(worker), *args, "--out", str(out)],
                                      env=env, stdout=log, stderr=subprocess.STDOUT))
    start = time.monotonic()
    try:
        while time.monotonic() - start < DEADLINE and any(p.poll() is None for p in procs):
            time.sleep(0.1)
        in_time = [p.poll() is not None for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        codes = [p.wait(timeout=30) for p in procs]
        for log in logs:
            log.close()
    ranks = []
    for rank in range(world):
        saved = out / f"rank{rank}.pt"
        jsonl = out / f"rank{rank}.jsonl"
        trace = out / f"rank{rank}.trace"
        ranks.append({
            "in_time": in_time[rank], "code": codes[rank],
            "saved": torch.load(saved, weights_only=False) if saved.exists() else None,
            "records": [__import__("json").loads(line) for line in jsonl.read_text().splitlines()] if jsonl.exists() else [],
            "trace": trace.read_text().splitlines() if trace.exists() else [],
            "log": (out / f"rank{rank}.log").read_text(errors="replace"),
        })
    return {"ranks": ranks, "seconds": time.monotonic() - start}


def where(run: dict) -> str:
    return "; ".join(f"rank {i}: {'ended' if r['in_time'] else 'still running at the deadline'}, exit {r['code']},"
                     f" last '{r['trace'][-1] if r['trace'] else 'no trace'}', log tail:"
                     f" {' / '.join(r['log'].strip().splitlines()[-4:])[-600:]}" for i, r in enumerate(run["ranks"]))


def _ended(run: dict) -> None:
    assert all(r["in_time"] for r in run["ranks"]) and [r["code"] for r in run["ranks"]] == [0] * len(run["ranks"]), where(run)


def _same(a: object, b: object, path: str = "") -> list[str]:
    """Where two saved states differ, bitwise."""
    if isinstance(a, torch.Tensor):
        same = isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(
            a.view(torch.uint8) if a.is_floating_point() else a, b.view(torch.uint8) if b.is_floating_point() else b)
        return [] if same else [path]
    if isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b):
            return [path]
        return [p for k in a for p in _same(a[k], b[k], f"{path}.{k}")]
    return [] if a == b else [path]


@pytest.mark.parametrize("wrap", ["ddp", "plain"])
@pytest.mark.parametrize("arm", ["probe", "compare"])
def test_a_probe_on_a_ddp_model_issues_no_collective_and_leaves_the_next_step_unchanged(
        arm: str, wrap: str, tmp_path: Path) -> None:
    """`probe`: `probe=` a fixed batch; `compare`: that and `replica_probe=True` with the world as the replica group.
    `plain`: the same model with no DDP wrapper (each rank trains its own copy), still two Gloo ranks."""
    plain = ["--plain"] if wrap == "plain" else []
    off = run_ranks(tmp_path / "off", "--arm", "off", *plain)
    on = run_ranks(tmp_path / arm, "--arm", arm, *plain)
    _ended(off)
    _ended(on)
    for rank in range(2):
        plain, probed = off["ranks"][rank]["saved"], on["ranks"][rank]["saved"]
        # The probe ran at step 2 (and 5) on this rank, without an error.
        probes = {r["step"]: r["probe"] for r in on["ranks"][rank]["records"] if "probe" in r}
        assert sorted(probes) == [2, 5] and not any("error" in p for p in probes.values()), probes
        # No collective inside optimizer.step(), where the probe runs: the same count as without a probe (none).
        assert [s["in_optimizer_step"] for s in probed["steps"]] == [s["in_optimizer_step"] for s in plain["steps"]], (
            rank, probed["steps"], plain["steps"])
        # Every step makes the collectives it made without a probe, and has the same loss, bitwise.
        assert probed["steps"] == plain["steps"], (rank, probed["steps"], plain["steps"])
        # After the ordinary step that follows the probe: every parameter, buffer, gradient and optimizer state and the
        # generators' states, bitwise.
        assert _same(probed["state"], plain["state"]) == [], (rank, _same(probed["state"], plain["state"]))
        written = {r["step"]: r for r in on["ranks"][rank]["records"] if "replica_probe" in r}
        if arm == "compare":
            # The compare was made on each probe step, with that step's replica observation (not due by schedule).
            assert sorted(written) == [2, 5], sorted(written)
            for record in written.values():
                assert "replica" in record and record["replica_probe"]["device"] == "cpu"
                # Named as the probe's histograms name them: under the name the model given to `init` gives them.
                prefix = "" if wrap == "plain" else "module."
                assert set(record["replica_probe"]["blocks"]) == {f"{prefix}blocks.{i}" for i in range(3)}, record["replica_probe"]
                assert set(record["replica_probe"]["blocks"]) == set(record["probe"]["histograms"])
                assert record["replica_probe"]["unread"] == {} and record["replica_probe"]["group"] == [0, 1]
        else:
            assert written == {}
    if arm == "compare":
        # A healthy run of a model with BatchNorm: under DDP the weights are equal and each rank's running statistics
        # its own at the probe, so the steps read buffers_differ; with no wrapper the weights differ too. Nothing is
        # raised either way.
        from tensorquill import activation_compare as ac

        records = [r for rank in on["ranks"] for r in rank["records"]]
        found = ac.compare_probes(records)
        assert found["incidents"] == [] and found["not_compared"]["by_why"] == {
            ("weights_differ" if wrap == "plain" else "buffers_differ"): 2}, found


@pytest.mark.parametrize("fault", ["stopped", "raised"])
def test_on_ddp_a_rank_that_stops_or_whose_probe_raises_leaves_its_peer_running_to_the_end(fault: str, tmp_path: Path) -> None:
    """Under DDP the compare's probe runs on the module inside the wrapper and issues no collective, so a rank whose
    session stopped (its sink fails from step 3, and it skips the probes after) or whose probe raises part-way (rank 1,
    at every probe, in its first layer) cannot leave its peer's collectives unmatched: both ranks train every step,
    under a deadline that ends every process. Under sharding the same faults aborted one process (the probe is off
    there, `test_fsdp_probe_guard.py`)."""
    more = ["--stop-sink-at", "3"] if fault == "stopped" else ["--raise-probe"]
    off = run_ranks(tmp_path / "off", "--arm", "off")
    run = run_ranks(tmp_path / fault, "--arm", "compare", *more)
    _ended(off)
    _ended(run)
    healthy, faulty = run["ranks"]
    for rank, plain in zip(run["ranks"], off["ranks"]):
        assert sum(line.endswith(" done") for line in rank["trace"]) == 6, where(run)
        # Each step made the collectives it makes with no probe at all, none inside optimizer.step().
        assert [s["collectives"] for s in rank["saved"]["steps"]] == [s["collectives"] for s in plain["saved"]["steps"]]
        assert all(s["in_optimizer_step"] == 0 for s in rank["saved"]["steps"]), rank["saved"]["steps"]
    assert [r["step"] for r in healthy["records"]] == list(range(6))
    assert [r["step"] for r in healthy["records"] if "replica_probe" in r] == [2, 5]
    if fault == "stopped":
        assert "stopped capturing" in faulty["log"] and not any(r["step"] >= 3 for r in faulty["records"])
    else:
        by_step = {r["step"]: r for r in faulty["records"]}
        assert all("error" in by_step[s]["probe"] and set(by_step[s]["replica_probe"]) == {"v", "launch", "group", "error"}
                   for s in (2, 5)), by_step
