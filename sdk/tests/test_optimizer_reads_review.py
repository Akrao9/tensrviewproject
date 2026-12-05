"""Faults found by an independent review of the lane that reads each optimizer's gradients at its own step
(2fb75ebc..175e54e2, Dec 5, 2026). Each test below fails at 175e54e2. On an Apple M1 Pro (CPU), Dec 5, 2026.

1. The per-optimizer read makes a device index tensor at every step once more than 32 optimizers step: each
   optimizer's parameters are a set of positions of their own, and the session's index cache (`_index`) keeps 32
   sets, so a cycle through more than 32 misses every time. On CUDA, `torch.tensor(..., device=cuda)` copies from
   pageable host memory with non_blocking=False, which PyTorch ends with a stream synchronize (`memcpy_and_sync`,
   aten/src/ATen/native/cuda/Copy.cu): one sync on the training thread per optimizer per step. An optimizer per
   parameter is what Hugging Face's layer-wise optimizers do (transformers/trainer_optimizer.py, stepped in a
   post-accumulate-grad hook) and PyTorch's optimizer-in-backward recipe. At 2fb75ebc no index is made per step (its
   norms were wrong there, which the lane fixed). Counted here on the CPU, where the copy syncs nothing: the count is
   what a CUDA run would sync on.

2. Megatron-LM's LayerWiseDistributedOptimizer (megatron/core/optimizer/layer_wise_optimizer.py at 4b11b8168)
   marks 16-bit weights `main_param_sharded` under bf16, while its docstring says DDP all-reduces every gradient and the
   distributed-optimizer options are off. A wrapper whose ddp_config has use_distributed_optimizer False all-reduces
   (param_and_grad_buffer.py line 772), so each main_grad is the whole reduced gradient. One marked weight must not
   stop the unmarked weights' main_grad from being read, as it was at 2fb75ebc.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

import tensorquill
from test_gradient_read_from_main_grad import Wrapped, _megatron_buffer, _net, _reference, _train

OPTIMIZERS = 48  # more than the 32 index sets the session keeps


@pytest.mark.parametrize("in_backward", [True, False])
def test_many_optimizers_make_no_device_index_at_each_step(in_backward, monkeypatch):
    torch.manual_seed(0)
    model = nn.Sequential(*[nn.Linear(4, 4, bias=False) for _ in range(OPTIMIZERS)])
    params = list(model.parameters())
    optimizers = {p: torch.optim.SGD([p], lr=1e-3) for p in params}
    names = {id(p): name for name, p in model.named_parameters()}
    stepped: dict[str, float] = {}

    def step(p: torch.Tensor) -> None:
        stepped[names[id(p)]] = float(torch.linalg.vector_norm(p.grad))
        optimizers[p].step()
        optimizers[p].zero_grad()

    if in_backward:
        for p in params:
            p.register_post_accumulate_grad_hook(step)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=8, heartbeat_seconds=None)
    made: list[object] = []
    real = torch.tensor

    def counting(*args, **kwargs):  # noqa: ANN002, ANN003
        if kwargs.get("device") is not None:
            made.append(kwargs["device"])
        return real(*args, **kwargs)

    wanted = []
    torch.manual_seed(1)
    for i in range(20):
        if i == 10:  # past the first steps, where a session may make what it keeps
            monkeypatch.setattr(torch, "tensor", counting)
        stepped.clear()
        model(torch.randn(2, 4)).pow(2).mean().backward()
        if not in_backward:
            for p in params:
                step(p)
        wanted.append(dict(stepped))
    monkeypatch.setattr(torch, "tensor", real)
    session.close()
    assert made == [], f"{len(made)} device tensors made in 10 steps of {OPTIMIZERS} optimizers"
    records = [r for r in sink.records if "step" in r]
    assert len(records) == len(wanted)
    for record, want in zip(records, wanted):
        assert record["grad_norms"] == pytest.approx(want, rel=1e-6)


def test_a_marked_weight_does_not_stop_main_grad_under_an_all_reduce_wrapper():
    inner = _net()
    model = Wrapped(inner, distributed=False)  # ddp_config.use_distributed_optimizer False: an all-reduce
    flat = _megatron_buffer(model.parameters())
    for p in inner.b.parameters():
        p.main_param_sharded = True  # as LayerWiseDistributedOptimizer marks a 16-bit weight under bf16
    records, _ = _train(model, flat)
    unmarked = ("a.weight", "a.bias", "c.weight", "c.bias")
    for got, want in zip(records, _reference()):
        read = {k.removeprefix("module."): v for k, v in got["grad_norms"].items()}
        assert {k: read.get(k) for k in unmarked} == {k: want["grad_norms"][k] for k in unmarked}, got["step"]
