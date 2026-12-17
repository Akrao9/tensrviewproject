"""One rank of the OLMo-core two-rank run (`test_olmo_core_two_ranks.py`), run as a script: the tiny trainer of
`test_olmo_core_callback.py` sharded by FSDP2 (OLMo-core's `DataParallelType.fsdp`) over two CPU ranks on Gloo, each
started with the environment of a node of its own (RANK, WORLD_SIZE 2, LOCAL_RANK 0, LOCAL_WORLD_SIZE 1), with
TensorQuill's callback given no run ID and both ranks writing to one folder (`TENSORQUILL_DIR`). Not a test module."""

from __future__ import annotations

import os
import sys
from datetime import timedelta
from pathlib import Path

STEPS = 6


def main(tmp: Path) -> None:
    import torch.distributed as dist
    from olmo_core.distributed.parallel import DataParallelType
    from olmo_core.distributed.utils import init_distributed
    from olmo_core.train.train_module.transformer.config import TransformerDataParallelConfig

    import test_olmo_core_callback as base
    from tensorquill.olmo_core import TensorQuillCallback

    init_distributed(backend="gloo", timeout=timedelta(seconds=60))
    try:
        rank = dist.get_rank()
        configs = base._configs(tmp, steps=STEPS) if rank == 0 else None  # rank 0 writes the tokens file
        dist.barrier()
        configs = configs or base._configs(tmp, steps=STEPS)
        configs["train_module"].dp_config = TransformerDataParallelConfig(name=DataParallelType.fsdp)
        trainer = base._build(configs)
        trainer.add_callback("tensorquill", TensorQuillCallback())
        trainer.fit()
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
