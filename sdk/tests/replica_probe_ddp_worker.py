"""One rank of `test_replica_probe_ddp.py`: a small model with BatchNorm wrapped in
`DistributedDataParallel` (Gloo, CPU), trained a few steps with `tensorquill.init` given the wrapper,
in one of three arms: no probe, `probe=` a fixed batch, or that and `replica_probe=True`.

    RANK=0 WORLD_SIZE=2 MASTER_ADDR=127.0.0.1 MASTER_PORT=... \
        python replica_probe_ddp_worker.py --arm off|probe|compare --out DIR [--stop-sink-at N] [--raise-probe]

Every collective is counted: the Python-level ones of `torch.distributed` (DDP broadcasts its buffers
through `_broadcast_coalesced`) and each gradient bucket's all-reduce, through a DDP communication hook
that does the default all-reduce. It leaves in DIR: `rank<r>.trace` (one line a stage),
`rank<r>.jsonl` (the records its sink was handed), and `rank<r>.pt`: each step's loss and its count
of collectives (those made inside `optimizer.step()`, where the probe runs, apart), and after the step
that follows the first probe every parameter, buffer, gradient and optimizer state and the CPU, `random`
and NumPy generator states.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

import tensorquill

try:  # imported in both arms, so that its generator's state is compared whether or not anything else imports it
    import numpy  # noqa: F401
except ImportError:
    pass

STEPS, PROBE_EVERY, EVERY = 6, 3, 2
COUNTED = ("all_reduce", "broadcast", "all_gather", "all_gather_into_tensor", "all_gather_object", "barrier",
           "broadcast_object_list", "reduce_scatter", "reduce_scatter_tensor", "all_to_all", "all_to_all_single",
           "gather", "scatter", "reduce", "send", "recv", "isend", "irecv", "_broadcast_coalesced")


class Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.linear = nn.Linear(width, width)
        self.norm = nn.BatchNorm1d(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.norm(self.linear(x)))


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inp = nn.Linear(8, 16)
        self.blocks = nn.ModuleList([Block(16) for _ in range(3)])
        self.out = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.inp(x)
        for block in self.blocks:
            x = block(x)
        return self.out(x)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["off", "probe", "compare"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--stop-sink-at", type=int, default=None)
    parser.add_argument("--raise-probe", action="store_true")
    parser.add_argument("--plain", action="store_true", help="no DDP wrapper: each rank trains its own copy")
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    trace = (args.out / f"rank{rank}.trace").open("a", buffering=1)

    def say(text: str) -> None:
        trace.write(f"{time.time():.3f} {text}\n")

    dist.init_process_group("gloo")
    counts = {"all": 0}

    def counting(name: str, original):  # noqa: ANN001, ANN202
        def call(*a, **k):  # noqa: ANN002, ANN003, ANN202
            counts["all"] += 1
            return original(*a, **k)
        return call

    for name in COUNTED:
        if hasattr(dist, name):
            setattr(dist, name, counting(name, getattr(dist, name)))
    torch.manual_seed(0)
    random.seed(0)
    if "numpy" in sys.modules:
        sys.modules["numpy"].random.seed(0)  # seeded from the system's entropy otherwise, so every run differs
    model: nn.Module = Net()
    if not args.plain:
        model = nn.parallel.DistributedDataParallel(model)  # broadcast_buffers left at its default, True
        from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook

        def hook(state, bucket):  # noqa: ANN001, ANN202
            counts["all"] += 1
            return allreduce_hook(state, bucket)

        model.register_comm_hook(None, hook)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)

    class Sink:
        """Writes what it is handed; with --stop-sink-at, rank 1's raises from that step on."""

        def __init__(self) -> None:
            self.file = (args.out / f"rank{rank}.jsonl").open("w", buffering=1)

        def write(self, records: list) -> None:
            if args.stop_sink_at is not None and rank == 1 and any(r.get("step", -1) >= args.stop_sink_at for r in records):
                raise OSError("planted: the sink fails on rank 1")
            for record in records:
                self.file.write(json.dumps(record, default=str) + "\n")

        def close(self) -> None:
            self.file.close()

    fixed = torch.randn(4, 8, generator=torch.Generator().manual_seed(1))
    probe = None
    if args.arm != "off":
        probe = fixed
        if args.raise_probe:
            def probe(m: nn.Module) -> torch.Tensor:  # noqa: F811
                # On rank 1 the forward raises part-way, in its first layer (a batch of the wrong width): through a
                # DDP wrapper that is after the wrapper's buffer broadcast and before it ends its forward.
                return m(fixed[:, :5] if rank == 1 else fixed)
    options = {"replica_probe": True, "replica_group": dist.group.WORLD} if args.arm == "compare" else {}
    session = tensorquill.init(model, sink=Sink(), every=EVERY, run_id="replica-probe-ddp", probe=probe,
                               probe_every=PROBE_EVERY, heartbeat_seconds=None, stack_seconds=None, **options)
    say("session started")
    # Every rank's init is done before any rank's first step ends: with no DDP wrapper nothing else orders them, and
    # a rank whose launch read came before rank 0 had set its launch would write null at every probe.
    dist.barrier()
    data = torch.Generator().manual_seed(100 + rank)
    steps = []
    state = None
    for step in range(args.steps):
        x, y = torch.randn(8, 8, generator=data), torch.randn(8, 4, generator=data)
        before = counts["all"]
        say(f"step {step} forward")
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        say(f"step {step} optimizer")
        at_step = counts["all"]
        optimizer.step()
        in_step = counts["all"] - at_step
        steps.append({"loss": loss.item().hex(), "collectives": counts["all"] - before, "in_optimizer_step": in_step})
        if step == PROBE_EVERY:  # the ordinary step after the first probe (step PROBE_EVERY - 1)
            numpy = sys.modules.get("numpy")
            state = {
                "parameters": {n: p.detach().clone() for n, p in model.named_parameters()},
                "buffers": {n: b.detach().clone() for n, b in model.named_buffers()},
                "grads": {n: p.grad.detach().clone() for n, p in model.named_parameters()},
                "optimizer": {i: {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in s.items()}
                              for i, s in enumerate(optimizer.state.values())},
                "torch_rng": torch.get_rng_state(),
                "random": random.getstate(),
                "numpy": None if numpy is None else repr(numpy.random.get_state()),
            }
        optimizer.zero_grad()
        if step == 0 and getattr(session, "_launch_read", None) is not None:
            # The launch's second read runs on its own thread from the end of the first step, and records carry null
            # until it returns: wait for it, so every probe record names the launch (no effect on training).
            session._launch_read.done.wait(120)
        say(f"step {step} done")
    say("training finished")
    session.close()
    torch.save({"steps": steps, "state": state}, args.out / f"rank{rank}.pt")
    dist.destroy_process_group()
    say("exit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
