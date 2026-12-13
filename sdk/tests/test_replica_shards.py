"""Replica coverage must depend on placement even when every local shape agrees.

The two-rank case builds real FSDP2 shards on the CPU without running their forward pass, which PyTorch 2.6 cannot
do there, and plants its drift in a real replica whose local shape equals the bias shard's."""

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
from tensorquill.evidence import compare_replicas


@pytest.mark.skipif(not dist.is_available(), reason="needs torch.distributed")
def test_hybrid_group_must_keep_the_shard_coordinate(monkeypatch):
    from torch.distributed.tensor import Partial, Replicate, Shard

    mesh = SimpleNamespace(mesh=torch.tensor([[0, 1], [2, 3]]), get_coordinate=lambda: (0, 0))
    monkeypatch.setattr(D, "DTensor", SimpleNamespace)
    hybrid = SimpleNamespace(device_mesh=mesh, placements=(Replicate(), Shard(0)))
    partial = SimpleNamespace(device_mesh=mesh, placements=(Partial(), Replicate()))
    flat = nn.Parameter(torch.ones(2))
    flat._fsdp_flattened = True
    params = [nn.Parameter(torch.ones(2)), hybrid, partial, flat]
    assert D._replica_exclusions(params, [0, 2]) == {2, 3}
    for ranks in ([0, 1], [0, 1, 2, 3], [0, 4], None):
        assert D._replica_exclusions(params, ranks) == {1, 2, 3}


def _worker(out: Path):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor, Replicate

    dist.init_process_group("gloo", timeout=timedelta(seconds=30))
    try:
        rank = dist.get_rank()
        mesh = init_device_mesh("cpu", (2,))
        torch.manual_seed(0)
        model = nn.Linear(4, 4)
        fully_shard(model, mesh=mesh)
        for case in ("shards", "mixed"):
            train = case == "shards" and hasattr(torch.cpu.Stream, "record_event")
            if case == "mixed":
                value = torch.full((2,), float(rank + 1))
                model.extra = nn.Parameter(DTensor.from_local(value, mesh, [Replicate()], run_check=False))
            session = tensorquill.init(
                model, run_id=case, sink=tensorquill.JsonlSink(out / f"{case}.{rank}.jsonl"),
                replica_group=dist.group.WORLD, replica_every=1, every=1, auto_step=train,
                heartbeat_seconds=None, stack_seconds=None,
            )
            dist.barrier()
            with session:
                if train:
                    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                for step in range(16):
                    if train:
                        optimizer.zero_grad()
                        model(torch.ones(2, 4)).square().mean().backward()
                        optimizer.step()
                    else:
                        session.step(step)
            spread = D.replica_spread(model.parameters(), dist.group.WORLD)
            assert spread[:2].isnan().all()
            if case == "mixed":
                assert spread[2, 0] > 0
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="needs Gloo")
def test_two_real_fsdp2_shards_and_a_planted_replica_drift(tmp_path):
    from _ports import run_with_a_port

    src = Path(__file__).resolve().parents[1] / "src"
    done = run_with_a_port(
        lambda port: [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node=2",
                      "--master-addr=127.0.0.1", f"--master-port={port}", __file__, str(tmp_path)],
        env={**os.environ, "PYTHONPATH": str(src)}, timeout=100, folders=[tmp_path],
    )
    assert done.returncode == 0, done.stdout + done.stderr
    for case in ("shards", "mixed"):
        records = [json.loads(line) for path in tmp_path.glob(f"{case}.*.jsonl") for line in path.read_text().splitlines()]
        assert len(records) == 32
        for record in records:
            obs = record["replica"]
            assert set(obs["unread"]) == {"weight", "bias"}
            assert all("shard" in why for why in obs["unread"].values())
            assert set(obs["params"]) == ({"extra"} if case == "mixed" else set())
        result = compare_replicas(records)
        assert len(result["steps"]) == 16
        if case == "shards":
            assert result["replica_drift"] == []
            assert all(s["fingerprints_why"] == "no_parameters" for s in result["steps"])
        else:
            assert len(result["replica_drift"]) == 16


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
