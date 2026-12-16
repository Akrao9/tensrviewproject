"""Runs `fsdp_probe_worker.py` as real processes over Gloo on the CPU, under a deadline that ends every process, and
reads back what each rank left: for the two-rank probe tests.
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
import torch

from _ports import TRIES, port_taken
from _ports import free_port as _free_port

WORKER = Path(__file__).with_name("fsdp_probe_worker.py")
DEADLINE = 60.0  # seconds; the cases that end take a few


def cpu_fsdp2_supported() -> bool:
    """FSDP2 on the CPU needs `torch.cpu.Stream.record_event` (PyTorch 2.7 and later)."""
    stream = getattr(getattr(torch, "cpu", None), "Stream", None)
    return stream is not None and hasattr(stream, "record_event")


needs_cpu_fsdp2 = pytest.mark.skipif(not cpu_fsdp2_supported(), reason="FSDP2 on the CPU needs PyTorch 2.7 or later")


def _port_taken(out: Path) -> bool:
    log = out / "rank0.log"
    return log.exists() and port_taken(log.read_text(errors="replace"))


def run(flavor: str, out: Path, *more: str, steps: int = 16) -> dict:
    """One case, with the port chosen again (`_ports.TRIES` attempts in all) when another process took it between
    `_free_port` and rank 0's listen: that is this harness's race, not what the case is about."""
    for last in [False] * (TRIES - 1) + [True]:
        result = _run_once(flavor, out, *more, "--steps", str(steps))
        if last or not _port_taken(out):
            break
        shutil.rmtree(out)
    result["steps_asked"] = steps
    return result


def _read_lines(path: Path) -> list[str]:
    return path.read_text().splitlines() if path.exists() else []


def _run_once(flavor: str, out: Path, *more: str) -> dict:
    """Every rank of one case: whether each ended inside the deadline, its exit status, its trace, the records its
    sink was handed, its heartbeat phases and its output. Every process is ended before this returns."""
    out.mkdir()
    port = _free_port()
    source = str(Path(__file__).resolve().parents[1] / "src")
    world = 1 if flavor == "global" else 2
    procs, logs = [], []
    for rank in range(world):
        env = dict(
            os.environ, RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world), MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(port), OMP_NUM_THREADS="1",
            PYTHONPATH=os.pathsep.join(filter(None, [source, os.environ.get("PYTHONPATH")])),
        )
        for name in ("TORCHELASTIC_RESTART_COUNT", "GROUP_WORLD_SIZE"):
            env.pop(name, None)
        log = (out / f"rank{rank}.log").open("w")
        logs.append(log)
        procs.append(subprocess.Popen(
            # A RuntimeWarning is an error here: what the session says must not raise out of `init`.
            [sys.executable, "-W", "error::RuntimeWarning", str(WORKER), "--flavor", flavor, "--out", str(out), *more],
            env=env, stdout=log, stderr=subprocess.STDOUT,
        ))
    start = time.monotonic()
    try:
        while time.monotonic() - start < DEADLINE and any(p.poll() is None for p in procs):
            time.sleep(0.1)
            if procs[0].poll() is not None and _port_taken(out):
                break  # rank 1 would wait for a store that never came up: ended below, chosen again in `run`
        in_time = [p.poll() is not None for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        codes = [p.wait(timeout=30) for p in procs]
        for log in logs:
            log.close()
    assert all(p.poll() is not None for p in procs), "a rank's process is still running"
    ranks = []
    for rank in range(world):
        lines = [line.split(" ", 1)[1] for line in _read_lines(out / f"rank{rank}.trace")]
        jsonl = out / f"rank{rank}.jsonl"
        ranks.append({
            "in_time": in_time[rank], "code": codes[rank], "trace": lines,
            "steps": sum(line.endswith(" done") for line in lines),
            "records": [json.loads(line) for line in jsonl.read_text().splitlines()] if jsonl.exists() else [],
            "entered": len(_read_lines(out / f"probe-entered.rank{rank}")),
            "phases": [line.split(" ", 1)[1] for line in _read_lines(out / f"rank{rank}.phases")],
            "timed_phases": [(float(line.split(" ", 1)[0]), line.split(" ", 1)[1])
                             for line in _read_lines(out / f"rank{rank}.phases")],
            "log": (out / f"rank{rank}.log").read_text(),
            "params": (torch.load(out / f"rank{rank}.params.pt") if (out / f"rank{rank}.params.pt").exists() else None),
            "rng": (torch.load(out / f"rank{rank}.rng.pt") if (out / f"rank{rank}.rng.pt").exists() else None),
        })
    if any(r["code"] == 77 for r in ranks):
        pytest.skip(f"PyTorch {torch.__version__} cannot train this sharded model on the CPU with {flavor}: "
                    + " | ".join(r["log"].strip().splitlines()[-1] for r in ranks if r["code"] == 77))
    return {"ranks": ranks, "seconds": time.monotonic() - start}


def where(result: dict) -> str:
    steps = result.get("steps_asked", "?")
    return "; ".join(
        f"rank {i}: {'ended' if r['in_time'] else 'still running at the deadline'}, exit {r['code']}, {r['steps']} of {steps} steps,"
        f" last '{r['trace'][-1] if r['trace'] else 'no trace'}', log tail: {' / '.join(r['log'].strip().splitlines()[-3:])[-400:]}"
        for i, r in enumerate(result["ranks"])
    )


def probes(records: list[dict]) -> list[tuple[int, dict]]:
    """Each record's probe, with its step."""
    return [(r["step"], r["probe"]) for r in records if "probe" in r]
