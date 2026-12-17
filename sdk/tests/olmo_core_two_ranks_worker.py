"""One rank of the OLMo-core two-rank runs (`test_olmo_core_two_ranks.py`), run as a script: the tiny trainer of
`test_olmo_core_callback.py` sharded by FSDP2 (OLMo-core's `DataParallelType.fsdp`) over two CPU ranks on Gloo, each
started with the environment of a node of its own (RANK, WORLD_SIZE 2, LOCAL_RANK 0, LOCAL_WORLD_SIZE 1), with
TensorQuill's callback given no run ID and both ranks writing to one folder (`TENSORQUILL_DIR`). With `skip`, the
optimizer is SkipStepAdamW, trained 72 updates with the loss spike of `test_olmo_core_callback.py` planted on every
rank at its update 68, and each rank writes OLMo-core's own "optim/step skipped" of every update to
`<tmp>/skips<rank>.json`. Not a test module."""

from __future__ import annotations

import json
import sys
from datetime import timedelta
from pathlib import Path

STEPS = 6
SKIP_STEPS = 72


def main(tmp: Path, skip: bool) -> None:
    import torch.distributed as dist
    from olmo_core.distributed.parallel import DataParallelType
    from olmo_core.distributed.utils import init_distributed
    from olmo_core.train.train_module.transformer.config import TransformerDataParallelConfig

    import test_olmo_core_callback as base
    from tensorquill.olmo_core import TensorQuillCallback

    init_distributed(backend="gloo", timeout=timedelta(seconds=60))
    try:
        rank = dist.get_rank()
        options = {"optim": "skip_step_adamw", "steps": SKIP_STEPS} if skip else {"steps": STEPS}
        configs = base._configs(tmp, **options) if rank == 0 else None  # rank 0 writes the tokens file
        dist.barrier()
        configs = configs or base._configs(tmp, **options)
        configs["train_module"].dp_config = TransformerDataParallelConfig(name=DataParallelType.fsdp)
        trainer = base._build(configs)
        spy = base._SkipSpy() if skip else None
        if spy is not None:
            trainer.add_callback("spy", spy)
        trainer.add_callback("tensorquill", TensorQuillCallback())
        trainer.fit()
        if spy is not None:
            (tmp / f"skips{rank}.json").write_text(json.dumps(spy.skipped))
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:] == ["skip"])
