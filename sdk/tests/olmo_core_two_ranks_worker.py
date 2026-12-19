"""One rank of the OLMo-core two-rank runs (`test_olmo_core_two_ranks.py`), run as a script: the tiny trainer of
`test_olmo_core_callback.py` sharded by FSDP2 (OLMo-core's `DataParallelType.fsdp`) over two CPU ranks on Gloo, each
started with the environment of a node of its own (RANK, WORLD_SIZE 2, LOCAL_RANK 0, LOCAL_WORLD_SIZE 1), with
TensorQuill's callback given no run ID and both ranks writing to one folder (`TENSORQUILL_DIR`). With `skip`, the
optimizer is SkipStepAdamW, trained 72 updates with the loss spike of `test_olmo_core_callback.py` planted on every
rank at its update 68, each rank records a metric of its own, `experiment/rank`, and writes OLMo-core's own
"optim/step skipped" of every update to `<tmp>/skips<rank>.json`. With `metrics`, OLMo-core's bookkeeping runs on its own thread (`async_bookkeeping`) and
collects its metrics every 3 updates; each rank records a metric of its own, `experiment/rank`, and writes what its
callbacks were handed and on which threads to `<tmp>/metrics<rank>.json`. With `STACKS_AFTER_SECONDS` in the
environment, every thread's stack is written to stderr once that many seconds after the start, so that a rank still
running then (waiting in a collective, or for a thread) says where; a rank that crashes writes them as it ends.

Every case saves its checkpoints synchronously. OLMo-core 2.6.0 records an asynchronous save's duration on the step
its completion falls on, which can differ between the ranks (on one the dry-run batch's, on the other the first
update's); its reduction of the metrics then all-reduces tensors of different sizes on the two ranks, and both wait
there without end, silent: forced on macOS with Python 3.12.3, PyTorch 2.11.0 and OLMo-core 2.6.0 (Dec 17, 2026),
with and without the TensorQuill callback. Not a test module."""

from __future__ import annotations

import faulthandler
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

STEPS = 6
SKIP_STEPS = 72


def main(tmp: Path, case: str | None) -> None:
    faulthandler.enable()
    if os.environ.get("STACKS_AFTER_SECONDS"):
        faulthandler.dump_traceback_later(float(os.environ["STACKS_AFTER_SECONDS"]))
    import torch.distributed as dist
    from olmo_core.distributed.parallel import DataParallelType
    from olmo_core.distributed.utils import init_distributed
    from olmo_core.train.train_module.transformer.config import TransformerDataParallelConfig

    import test_olmo_core_callback as base
    from tensorquill.integrations.olmo_core import TensorQuillCallback

    init_distributed(backend="gloo", timeout=timedelta(seconds=60))
    try:
        rank = dist.get_rank()
        skip = case == "skip"
        options = {"optim": "skip_step_adamw", "steps": SKIP_STEPS} if skip else {"steps": STEPS}
        configs = base._configs(tmp, **options) if rank == 0 else None  # rank 0 writes the tokens file
        dist.barrier()
        configs = configs or base._configs(tmp, **options)
        configs["train_module"].dp_config = TransformerDataParallelConfig(name=DataParallelType.fsdp)
        if case == "metrics":
            configs["trainer"].async_bookkeeping = True
            configs["trainer"].metrics_collect_interval = 3
        trainer = base._build(configs)
        trainer.callbacks["checkpointer"].save_async = False
        metrics = None
        if case == "metrics":
            from test_olmo_core_metrics import _Metrics

            class Metrics(_Metrics):
                def post_train_batch(self) -> None:
                    super().post_train_batch()
                    self.trainer.record_metric("experiment/rank", float(rank))

            metrics = Metrics()
            trainer.add_callback("spy", metrics)
        spy = None
        if skip:
            class SkipSpy(base._SkipSpy):
                def post_train_batch(self) -> None:
                    super().post_train_batch()
                    self.trainer.record_metric("experiment/rank", float(rank))

            spy = SkipSpy()
            trainer.add_callback("spy", spy)
        trainer.add_callback("tensorquill", TensorQuillCallback())
        trainer.fit()
        if spy is not None:
            (tmp / f"skips{rank}.json").write_text(json.dumps(spy.skipped))
        if metrics is not None:
            (tmp / f"metrics{rank}.json").write_text(json.dumps({"given": metrics.given,
                                                                 "threads": sorted(metrics.threads)}))
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None)
