"""The slice label each rank writes (`slices` on the first record of an attempt): `distributed.slice_table` read at
`init` from each parameter's placements and device mesh, on the host, and written by the writer thread.

The table's rows build their parameters by hand (a stand-in for a DTensor, as `test_replica_shards.py` does), so they
run on every floor without torch.distributed set up. The two-rank row shards a real model with `fully_shard` and takes
no forward pass, which PyTorch 2.6 can do on the CPU; the rows that train under FSDP2 are in
`test_whole_norms_ranks.py`.

Deliberate breaks, each made on the code of Dec 16, 2026 and taken out again, run on the five `test_whole_norms*.py`
files and `test_capture_stopped_every_reader.py` (macOS, CPU, PyTorch 2.15.0, Python 3.12):

- summing over replicas (a Replicate axis of the mesh taken whole in `slice_table`, so a hybrid mesh's replicas join
  the shard group), 2 fail: the table test here and `test_whole_norms_ranks.py`'s hybrid test;
- the label not made again when a parameter unfrozen after `init` is added (`Session._add_params`), 1 fails: the
  unfrozen-parameter test here.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn

import tensorquill
from tensorquill import distributed as D

needs_distributed = pytest.mark.skipif(not dist.is_available(), reason="needs torch.distributed")


class _Mesh:
    def __init__(self, grid, coordinate):
        self.mesh = torch.tensor(grid)
        self._coordinate = coordinate

    def get_coordinate(self):
        return self._coordinate


def _param(placements, mesh, whole, local):
    """A stand-in for a sharded DTensor parameter: its placements, mesh, whole and local element counts."""
    return SimpleNamespace(placements=placements, device_mesh=mesh, numel=lambda: whole,
                           to_local=lambda: torch.empty(local, device="meta"))


@needs_distributed
def test_the_table_names_each_sharded_parameter_with_its_slice_and_whole_counts_and_its_shard_group(monkeypatch):
    from torch.distributed.tensor import Partial, Replicate, Shard

    monkeypatch.setattr(D, "DTensor", SimpleNamespace)
    hybrid = _Mesh([[0, 1], [2, 3]], (1, 0))  # this is rank 2: replica group 1, shard 0
    flat = nn.Parameter(torch.ones(2))
    flat._fsdp_flattened = True
    table = D.slice_table([
        ("sharded", _param((Replicate(), Shard(0)), hybrid, 12, 6)),
        ("replicated", _param((Replicate(), Replicate()), hybrid, 12, 12)),
        ("partial", _param((Replicate(), Partial()), hybrid, 12, 12)),
        ("outside", _param((Shard(0),), _Mesh([0, 1], None), 12, 0)),
        ("flat", flat),
        ("plain", nn.Parameter(torch.ones(3))),
        ("alone", _param((Shard(0),), _Mesh([2], (0,)), 12, 12)),  # a mesh of one rank: its value is the whole one
    ])
    assert table["params"] == {"sharded": {"local": 6, "whole": 12, "ranks": [2, 3]}}
    assert set(table["not_combined"]) == {"partial", "outside", "flat"}
    assert "FSDP1" in table["not_combined"]["flat"] and "Partial" in table["not_combined"]["partial"]
    assert D.slice_table([("plain", nn.Parameter(torch.ones(3)))]) is None


def test_the_table_reads_no_value_of_a_parameter():
    """Built from a DTensor on `meta`, which holds no value: any read of one would raise."""
    if not dist.is_available():
        pytest.skip("needs torch.distributed")
    from torch.distributed.tensor import Shard

    D_ = D.DTensor
    assert D_ is not None
    local = torch.empty(3, 4, device="meta")
    mesh = _Mesh([0, 1], (1,))
    fake = SimpleNamespace(placements=(Shard(0),), device_mesh=mesh, numel=lambda: 24, to_local=lambda: local)
    original = D.DTensor
    try:
        D.DTensor = SimpleNamespace
        assert D.slice_table([("w", fake)])["params"]["w"] == {"local": 12, "whole": 24, "ranks": [0, 1]}
    finally:
        D.DTensor = original


def _worker(out: Path, arm: str) -> None:
    dist.init_process_group("gloo", timeout=timedelta(seconds=30))
    try:
        rank = dist.get_rank()
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 1))
        if arm.startswith("fsdp2"):
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.fsdp import fully_shard

            fully_shard(model, mesh=init_device_mesh("cpu", (2,)))
        else:
            from torch.distributed.fsdp import FullyShardedDataParallel

            model = FullyShardedDataParallel(model, device_id=torch.device("cpu"), use_orig_params=arm == "fsdp1")
        unfreeze = arm == "fsdp2-unfreeze"
        if unfreeze:
            model[1].weight.requires_grad_(False)
        session = tensorquill.init(model, run_id="label", sink=tensorquill.JsonlSink(out / f"{arm}.{rank}.jsonl"),
                                   every=1, auto_step=False, heartbeat_seconds=None, stack_seconds=None,
                                   **({"grads": True} if unfreeze else {}))
        with session:
            for step in range(3):
                if not arm.startswith("fsdp2"):  # FSDP1 trains on the CPU on every floor
                    model(torch.ones(2, 4)).sum().backward()
                if unfreeze and step == 1:
                    model[1].weight.requires_grad_(True)
                if unfreeze:
                    session.record_grads()
                session.step()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@needs_distributed
def test_two_ranks_of_a_real_fully_shard_label_their_slices_and_share_one_launch(tmp_path, monkeypatch):
    every = _two_ranks(tmp_path, "fsdp2", monkeypatch)
    labels = {}
    for rank in (0, 1):
        records = every[rank]
        found = [r["slices"] for r in records if "slices" in r]
        assert found, records
        labels[rank] = found[-1]
    # Linear(4, 3)'s weight of 12 elements over two ranks: rows 0-1 and row 2; Linear(3, 1)'s bias of one: 1 and 0.
    assert labels[0]["params"]["0.weight"] == {"local": 8, "whole": 12, "ranks": [0, 1]}
    assert labels[1]["params"]["0.weight"] == {"local": 4, "whole": 12, "ranks": [0, 1]}
    assert (labels[0]["params"]["1.bias"]["local"], labels[1]["params"]["1.bias"]["local"]) == (1, 0)
    assert labels[0]["launch"] == labels[1]["launch"] and len(labels[0]["launch"]) == 32
    # Each label names its writer's rank in the process group, the rank its records carry.
    assert [labels[rank]["rank"] for rank in (0, 1)] == [0, 1]
    assert all(r["rank"] == rank for rank in (0, 1) for r in every[rank])


def _entry(index: int, out: Path, arm: str) -> None:
    os.environ["RANK"] = str(index)
    _worker(out, arm)


def _two_ranks(out: Path, arm: str, monkeypatch) -> dict[int, list[dict]]:
    """Two spawned ranks of `_worker`, with the variables they read set in this process only for the test."""
    import torch.multiprocessing as mp

    if "GLOO_SOCKET_IFNAME" not in os.environ:
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    for name, value in (("MASTER_ADDR", "127.0.0.1"), ("MASTER_PORT", str(29700 + (os.getpid() + len(arm)) % 200)),
                        ("WORLD_SIZE", "2")):
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("RANK", raising=False)
    mp.start_processes(_entry, args=(out, arm), nprocs=2, start_method="spawn")
    return {rank: [json.loads(line) for line in (out / f"{arm}.{rank}.jsonl").read_text().splitlines()]
            for rank in (0, 1)}


@needs_distributed
@pytest.mark.parametrize("arm", ["fsdp1", "fsdp1-flat"])
def test_fsdp1_is_labelled_not_combined_and_the_view_says_so(tmp_path, arm, monkeypatch):
    from tensorquill import evidence as ev
    from tensorquill import evidence_whole

    records = _two_ranks(tmp_path, arm, monkeypatch)
    labels = [r["slices"] for rank in (0, 1) for r in records[rank] if "slices" in r]
    assert labels and all(label["params"] == {} and label["not_combined"] for label in labels)
    assert all("FSDP1" in reason for label in labels for reason in label["not_combined"].values())
    found = ev.whole_series(records)
    assert all(entry["groups"] == [] for entry in found["steps"]) and found["not_combined"] == labels[-1]["not_combined"]
    held = {}
    for rank in (0, 1):
        held[rank] = evidence_whole.RankSlices(rank)
        held[rank].feed(records[rank])
    block = evidence_whole.newest_whole(held)
    lines = evidence_whole.whole_lines({"whole_norms": block})
    assert any(line.startswith("Whole norms not combined for ") and "FSDP1" in line for line in lines), lines
    words = ev.build_evidence(records[0])["slices"]["words"]
    assert "FSDP1" in words and "not combined" in words


def test_a_model_that_shards_nothing_writes_its_records_as_before(tmp_path):
    model = nn.Linear(4, 2)
    session = tensorquill.init(model, run_id="plain", sink=tensorquill.JsonlSink(tmp_path / "plain.jsonl"), every=1,
                               auto_step=False, heartbeat_seconds=None, stack_seconds=None)
    with session:
        session.step()
    records = [json.loads(line) for line in (tmp_path / "plain.jsonl").read_text().splitlines()]
    assert records and all("slices" not in r for r in records)


@needs_distributed
def test_a_parameter_unfrozen_after_init_is_labelled_from_the_step_it_is_recorded(tmp_path, monkeypatch):
    """Linear(3, 1)'s weight, frozen at init and unfrozen after step 1, is recorded from then on (`_add_params`),
    and the label each rank writes last names its slice, so its whole values are made from the step it is recorded."""
    records = _two_ranks(tmp_path, "fsdp2-unfreeze", monkeypatch)
    for rank in (0, 1):
        labels = [r["slices"] for r in records[rank] if "slices" in r]
        assert labels[-1]["params"]["1.weight"] == {"local": (3, 0)[rank], "whole": 3, "ranks": [0, 1]}
        assert labels[-1]["launch"] is not None
