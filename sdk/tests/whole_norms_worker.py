"""One rank of the whole-norms runs (`test_whole_norms_ranks.py`): a small model trained four steps on one global batch
from one seed, on one process (`one`), on two ranks under FSDP2 (`fsdp2`) or on four ranks on a hybrid mesh of two
replica groups of two shards (`hybrid`). Every rank takes an equal share of the global batch and the loss is a mean,
so the averaged gradient FSDP2 gives each rank is the one-process run's. No dropout or batch statistics. Each rank
also writes the whole parameters' norms it computes itself (`full_tensor`, a collective of its own) beside its
records. Not a test module."""

from __future__ import annotations

import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

import tensorquill

STEPS = 4
BATCH = 4


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(8, 6)  # 48 weights: 3 rows a rank on two ranks
        self.b = nn.Linear(6, 3)  # 3 rows over two ranks: 2 and 1
        self.tiny = nn.Parameter(torch.full((1,), 1.5))  # one element: an empty slice on the second rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(torch.tanh(self.a(x))) * self.tiny


def _whole(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.full_tensor() if hasattr(tensor, "full_tensor") else tensor


def main(rank: int, mode: str, out: Path) -> None:
    world = {"one": 1, "fsdp2": 2, "hybrid": 4}[mode]
    if world > 1:
        dist.init_process_group("gloo", rank=rank, world_size=world, timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(0)
        model = Net()
        if world > 1:
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.fsdp import fully_shard

            mesh = init_device_mesh("cpu", (2,) if mode == "fsdp2" else (2, 2),
                                    mesh_dim_names=("shard",) if mode == "fsdp2" else ("replicate", "shard"))
            for block in (model.a, model.b):
                fully_shard(block, mesh=mesh)
            fully_shard(model, mesh=mesh)
        names = [name for name, _ in model.named_parameters()]
        session = tensorquill.init(model, run_id=mode, sink=tensorquill.JsonlSink(out / f"{mode}.{rank}.jsonl"),
                                   grads=True, weights=2, every=1, heartbeat_seconds=None, stack_seconds=None)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        torch.manual_seed(1)
        batches = [torch.randn(BATCH, 8) for _ in range(STEPS)]
        share = BATCH // world
        own = []
        with session:
            for step in range(STEPS):
                optimizer.zero_grad()
                x = batches[step][rank * share:(rank + 1) * share]
                model(x).square().mean().backward()
                own.append({"grads": {n: float(_whole(p.grad).norm()) for n, p in zip(names, model.parameters())},
                            "weights": {n: float(_whole(p.detach()).norm()) for n, p in zip(names, model.parameters())}})
                optimizer.step()
        (out / f"{mode}.{rank}.own.json").write_text(json.dumps(own))
        if world > 1:
            dist.barrier()
    finally:
        if world > 1:
            dist.destroy_process_group()


def spawned(index: int, mode: str, out: str, port: str) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=port)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    main(index, mode, Path(out))
