"""One rank of `test_replica_probe_ranks.py`: a small model in `DistributedDataParallel` (Gloo, CPU), each rank on its own
data, trained 12 steps with `replica_probe=True` and a probe every 4 steps, the world as the replica group.

    RANK=0 WORLD_SIZE=3 MASTER_ADDR=127.0.0.1 MASTER_PORT=... \
        python replica_probe_ranks_worker.py --out DIR [--corrupt RANK] [--norm KIND]

With `--corrupt R`, rank R's second block adds 1e-3 to its output in forwards made without gradients only (the
probe's), from a hook registered before `init`: its weights and its training are untouched. `--norm` puts a layer in
each block: `batch` (BatchNorm1d, whose running statistics each rank updates in its own training forward; DDP's
`broadcast_buffers` left at its default), `untracked` (BatchNorm1d with `track_running_stats=False`), `layer`
(LayerNorm), `mutating` (a buffer the forward adds 1 to on rank 1 only), or none. `--frozen equal` freezes the first
layer's weight, and `--frozen differ` also shifts it by 0.01 on rank 1 after DDP has made the ranks' states equal;
`--subset` passes a `replica_params=` that selects the blocks' parameters only. It leaves `rank<r>.jsonl` in DIR.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

import tensorquill


class Counter(nn.Module):
    """Adds 1 to a buffer of its own at every forward made on `rank` and passes its input on: a buffer mutated in the
    forward on one process only."""

    def __init__(self, rank: int, on: int) -> None:
        super().__init__()
        self.register_buffer("seen", torch.zeros((), dtype=torch.int64))
        self.mutates = rank == on

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mutates:
            self.seen += 1
        return x


def norm(kind: str, rank: int) -> nn.Module:
    if kind == "batch":
        return nn.BatchNorm1d(16)  # running statistics, each rank's own between two training forwards
    if kind == "untracked":
        return nn.BatchNorm1d(16, track_running_stats=False)
    if kind == "layer":
        return nn.LayerNorm(16)
    if kind == "mutating":
        return Counter(rank, on=1)
    return nn.Identity()


class Net(nn.Module):
    def __init__(self, kind: str = "none", rank: int = 0) -> None:
        super().__init__()
        self.inp = nn.Linear(8, 16)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(16, 16), norm(kind, rank), nn.Tanh()) for _ in range(3)])
        self.out = nn.Linear(16, 4)
        # A buffer no forward changes: equal on every rank, so a compare with buffers equal is still made.
        self.register_buffer("scale", torch.full((16,), 0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.inp(x) * self.scale
        for block in self.blocks:
            x = block(x)
        return self.out(x)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corrupt", type=int, default=None)
    parser.add_argument("--norm", choices=["none", "batch", "untracked", "layer", "mutating"], default="none")
    parser.add_argument("--frozen", choices=["none", "equal", "differ"], default="none")
    parser.add_argument("--subset", action="store_true", help="replica_params= selects the blocks' parameters only")
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    dist.init_process_group("gloo")
    torch.manual_seed(0)
    net = Net(args.norm, rank)
    if args.frozen != "none":
        net.inp.weight.requires_grad_(False)  # frozen: no optimizer touches it, the replica observation leaves it out
    if args.corrupt == rank:
        def corrupt(_module, _args, output):  # noqa: ANN001, ANN202
            return output if torch.is_grad_enabled() else output + 1e-3
        net.blocks[1].register_forward_hook(corrupt)
    model = nn.parallel.DistributedDataParallel(net)
    if args.frozen == "differ" and rank == 1:
        with torch.no_grad():
            net.inp.weight.add_(0.01)  # after DDP made the ranks' states equal: only this frozen weight differs
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

    class Sink:
        def __init__(self) -> None:
            self.file = (args.out / f"rank{rank}.jsonl").open("w", buffering=1)

        def write(self, records: list) -> None:
            for record in records:
                self.file.write(json.dumps(record, default=str) + "\n")

        def close(self) -> None:
            self.file.close()

    fixed = torch.randn(4, 8, generator=torch.Generator().manual_seed(1))
    session = tensorquill.init(model, sink=Sink(), every=4, run_id="replica-probe-ranks", probe=fixed, probe_every=4,
                               replica_group=dist.group.WORLD, replica_probe=True, heartbeat_seconds=None,
                               stack_seconds=None,
                               **({"replica_params": lambda name, p: "blocks" in name} if args.subset else {}))
    data = torch.Generator().manual_seed(100 + rank)
    for step in range(12):
        x, y = torch.randn(8, 8, generator=data), torch.randn(8, 4, generator=data)
        ((model(x) - y) ** 2).mean().backward()
        optimizer.step()
        optimizer.zero_grad()
        if step == 0 and getattr(session, "_launch_read", None) is not None:
            # The second read of the launch runs on its own thread from the end of the first step, and records carry
            # null until it returns: wait for it, so every probe record names the launch.
            session._launch_read.done.wait(120)
    session.close()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
