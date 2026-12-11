"""Rows written into the session's device buffers on Apple MPS (Dec 10, 2026).

PyTorch 2.6.0 has no MPS kernel for `index_copy_` (`aten/src/ATen/native/native_functions.yaml` at v2.6.0 line 3102
dispatches `index_copy.out` for CPU and CUDA only; v2.15.0 adds `index_copy_out_mps`). A session on MPS that read
only part of its parameters' gradients, update sizes or weights (two fused Adams stepping two parts of one model)
stopped capture at its first step with `NotImplementedError`. Since Dec 6, 2026 (6e7b2d77) that is a stop with a
warning; before, it was raised out of `optimizer.step()`. A session on MPS now writes those rows with `index_put_`,
which has an MPS kernel at both tags, decided once at `init` from the session's device; on the CPU and on CUDA the
rows are still written with `index_copy_`, the operation the GPU check ran.

The MPS tests run only where MPS is available (an Apple Mac); CI has no MPS, so there they skip. Under PyTorch
2.15 the kernel exists, and the tests hold that `index_copy_` is not called on an MPS tensor at all.
"""

from __future__ import annotations

import warnings

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill.sink import MemorySink

MPS = torch.backends.mps.is_available()
needs_mps = pytest.mark.skipif(not MPS, reason="needs Apple MPS, which this machine does not have")


@pytest.fixture
def copies(monkeypatch):
    """The device type of every tensor `index_copy_` is called on while the test runs."""
    seen: list[str] = []
    original = torch.Tensor.index_copy_

    def spy(self, *args, **kwargs):
        seen.append(self.device.type)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "index_copy_", spy)
    return seen


def _two_parts(device: str, steps: int = 3, **options):
    """Two fused Adams over two parts of one model, each stepping its own part, with a session on the whole."""
    torch.manual_seed(0)
    parts = nn.ModuleDict({"a": nn.Linear(2, 2), "b": nn.Linear(2, 1)}).to(device)
    optimizers = [torch.optim.Adam(parts[name].parameters(), fused=True) for name in ("b", "a")]
    sink = MemorySink()
    session = tensorquill.init(parts, run_id="mps-rows", sink=sink, heartbeat_seconds=None, every=1, **options)
    try:
        for _ in range(steps):
            for name, optimizer in zip(("b", "a"), optimizers):
                parts[name](torch.ones(1, 2, device=device)).sum().backward()
                optimizer.step()
                optimizer.zero_grad()
    finally:
        session.close()
    return session, sink.records


OPTIONS = [{}, {"updates": True}, {"weights": 1}, {"updates": True, "weights": 1}]
IDS = ["grads", "updates", "weights", "updates-and-weights"]


@needs_mps
@pytest.mark.parametrize("options", OPTIONS, ids=IDS)
def test_two_fused_adams_on_mps_are_recorded_without_index_copy(copies, options):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        session, records = _two_parts("mps", **options)
    assert session.writer_error is None
    assert "mps" not in copies
    assert [r["step"] for r in records] == [0, 1, 2]
    for record in records:
        assert set(record["grad_norms"]) == {"a.weight", "a.bias", "b.weight", "b.bias"}


@pytest.mark.parametrize("options", OPTIONS, ids=IDS)
def test_on_the_cpu_the_rows_are_still_written_with_index_copy(copies, options):
    session, records = _two_parts("cpu", **options)
    assert session.writer_error is None
    assert copies and set(copies) == {"cpu"}
    assert [r["step"] for r in records] == [0, 1, 2]
