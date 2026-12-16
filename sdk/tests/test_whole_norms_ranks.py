"""Whole-parameter norms from real FSDP2 ranks on the CPU over Gloo: a two-rank run and a four-rank hybrid mesh against
a run on one process from the same seed on the same global batch (`whole_norms_worker.py`). The ranks' records are
read as the readers of records read them and combined by `whole_series`; neither pyarrow nor the server binary is
needed. FSDP2 trains on the CPU from PyTorch 2.7 on, so these rows skip on the 2.6 floor; the arithmetic is held there
by `test_whole_norms.py`'s built records.

Equality is within a relative tolerance of 1e-5, not bit for bit: the ranks sum in another order. Measured on macOS,
Python 3.12, PyTorch 2.15.0 (Dec 16, 2026): the largest relative difference from the one-process run was 7.3e-8 on two
ranks and 1.3e-7 on the hybrid mesh.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from tensorquill import evidence as ev

import whole_norms_worker as worker

TOLERANCE = 1e-5


def _cpu_fsdp2_supported() -> bool:
    stream = getattr(getattr(torch, "cpu", None), "Stream", None)
    return dist.is_available() and stream is not None and hasattr(stream, "record_event")


needs_cpu_fsdp2 = pytest.mark.skipif(not _cpu_fsdp2_supported(), reason="FSDP2 on the CPU needs PyTorch 2.7 or later")


def _run(mode: str, out: Path) -> None:
    import torch.multiprocessing as mp

    world = {"one": 1, "fsdp2": 2, "hybrid": 4}[mode]
    port = str(29900 + (os.getpid() + world) % 90)
    mp.start_processes(worker.spawned, args=(mode, str(out), port), nprocs=world, start_method="spawn")


def _records(mode: str, out: Path, world: int) -> dict[int, list[dict]]:
    return {rank: ev.load_records(out / f"{mode}.{rank}.jsonl", all_attempts=True) for rank in range(world)}


def _close(ours: float, theirs: float) -> bool:
    return abs(ours - theirs) <= TOLERANCE * max(abs(theirs), 1e-12)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = tmp_path_factory.mktemp("whole")
    for mode in ("one", "fsdp2", "hybrid"):
        _run(mode, out)
    return out


def _check_group(group: dict, one: dict, own: dict, step: int, worst: list) -> None:
    for name, value in one["grad_norms"].items():
        whole = group["params"][name]["grad_norm"]["whole"]
        assert _close(whole, value) and _close(whole, own["grads"][name]), (step, name, whole, value, own["grads"][name])
        worst.append(abs(whole - value) / value)
    assert _close(group["grad_norm"]["whole"], one["grad_norm"]), (step, group["grad_norm"], one["grad_norm"])
    if "weight_norms" in one:
        for name, value in one["weight_norms"].items():
            assert _close(group["params"][name]["weight_norm"]["whole"], value), (step, name)


@needs_cpu_fsdp2
def test_two_fsdp2_ranks_give_a_one_rank_runs_norms_for_every_step_and_parameter(runs):
    one = {r["step"]: r for r in _records("one", runs, 1)[0]}
    own = json.loads((runs / "fsdp2.0.own.json").read_text())
    found = ev.whole_series(_records("fsdp2", runs, 2))
    assert found["not_checked"] == [] and found["not_combined"] == {}
    steps = {entry["step"]: entry for entry in found["steps"]}
    assert sorted(steps) == list(range(worker.STEPS))
    assert any("weight_norms" in one[s] for s in one)
    worst: list[float] = []
    for step, entry in steps.items():
        assert entry["not_checked"] == [], entry["not_checked"]
        (group,) = entry["groups"]
        assert group["ranks"] == [0, 1]
        _check_group(group, one[step], own[step], step, worst)
        # tiny's one element is rank 0's; rank 1's slice is empty and counts 0.
        assert group["params"]["tiny"]["grad_norm"]["by_rank"]["1"] == 0.0
        # Each rank's own value is its slice's, below the whole one.
        assert all(v <= group["params"]["a.weight"]["grad_norm"]["whole"] * (1 + TOLERANCE)
                   for v in group["params"]["a.weight"]["grad_norm"]["by_rank"].values())
    print(f"largest relative difference from the one-rank run: {max(worst):.3g}")


@needs_cpu_fsdp2
def test_a_hybrid_mesh_combines_each_replica_group_and_never_sums_over_replicas(runs):
    one = {r["step"]: r for r in _records("one", runs, 1)[0]}
    own = json.loads((runs / "hybrid.0.own.json").read_text())
    found = ev.whole_series(_records("hybrid", runs, 4))
    worst: list[float] = []
    for entry in found["steps"]:
        assert entry["not_checked"] == [], entry["not_checked"]
        assert sorted(g["ranks"] for g in entry["groups"]) == [[0, 1], [2, 3]]
        for group in entry["groups"]:
            _check_group(group, one[entry["step"]], own[entry["step"]], entry["step"], worst)
    print(f"largest relative difference from the one-rank run: {max(worst):.3g}")


@needs_cpu_fsdp2
def test_a_rank_missing_from_the_fsdp2_run_leaves_every_whole_value_not_checked(runs):
    records = _records("fsdp2", runs, 2)
    del records[1]
    for entry in ev.whole_series(records)["steps"]:
        assert entry["groups"][0]["params"] == {} and "grad_norm" not in entry["groups"][0]
        assert [(e["why"], e["ranks"]) for e in entry["not_checked"]] == [("no_records", [1])]


@needs_cpu_fsdp2
def test_a_partly_written_last_line_is_no_record_so_its_step_reads_not_yet(runs, tmp_path):
    records = {0: ev.load_records(runs / "fsdp2.0.jsonl", all_attempts=True)}
    text = (runs / "fsdp2.1.jsonl").read_text().splitlines()
    cut = tmp_path / "fsdp2.1.jsonl"
    cut.write_text("\n".join(text[:-1]) + "\n" + text[-1][: len(text[-1]) // 2])
    records[1] = ev.load_records(cut, all_attempts=True)
    last = ev.whole_series(records)["steps"][-1]
    assert [(e["why"], e["ranks"]) for e in last["not_checked"]] == [("not_yet", [1])]
