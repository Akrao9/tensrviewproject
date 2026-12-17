"""One rank of the separate-nodes runs (`test_ranks_on_separate_nodes_processes.py`), run as a script: the model of
`whole_norms_worker.py` sharded by FSDP2 over two ranks, each started with the environment of a node of its own (RANK,
WORLD_SIZE 2, LOCAL_RANK 0, LOCAL_WORLD_SIZE 1, GROUP_RANK, MASTER_ADDR, MASTER_PORT), trained `STEPS` steps on its
share of one global batch, and `tensorquill.init` given no run ID, so rank 0's is shared through the process group's
store. The case (JSON) says where each rank writes (`TENSORQUILL_DIR`), which ranks send (`TENSORQUILL_ENDPOINT`),
which rank sleeps after each step, which closes its session early while training goes on, and whether each step
clips with `torch.nn.utils.clip_grad_norm_`. What the session said
of itself goes to `<out>/rank<N>.json`. Not a test module."""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

import tensorquill
from whole_norms_worker import BATCH, Net

STEPS = 6


def main(rank: int, case: dict, out: Path) -> None:
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        torch.manual_seed(0)
        model = Net()
        mesh = init_device_mesh("cpu", (2,))
        for block in (model.a, model.b):
            fully_shard(block, mesh=mesh)
        fully_shard(model, mesh=mesh)
        session = tensorquill.init(model, grads=True, every=1, heartbeat_seconds=None, stack_seconds=None)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        torch.manual_seed(1)
        batches = [torch.randn(BATCH * 2, 8) for _ in range(STEPS)]
        share = BATCH
        close_at = (case.get("close_at") or {}).get(str(rank))
        delay = (case.get("delay") or {}).get(str(rank), 0.0)
        for step in range(STEPS):
            optimizer.zero_grad()
            model(batches[step][rank * share:(rank + 1) * share]).square().mean().backward()
            if case.get("clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9)
            optimizer.step()
            time.sleep(delay)
            if close_at == step:
                session.close()
        session.close()
        (out / f"rank{rank}.json").write_text(json.dumps({"run_id": session.run.run_id, "rank": session.run.rank,
                                                         "group_rank": dist.get_rank()}))
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(int(os.environ["RANK"]), json.loads(sys.argv[1]), Path(sys.argv[2]))
