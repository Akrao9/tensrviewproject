"""A gradient read straight into the ring for an optimizer that holds one parameter (`Session._read_one`, 4eb5d432)
judges the gradient's layout and device only at its first read, then only its dtype. A parameter whose gradient is
dense at first and sparse later with the same dtype (an `nn.Embedding` switched to `sparse=True`) then has no norm
from the switch on: the sparse read raises inside the optimizer's own read, the whole read for that optimizer is
left out with one warning, and nothing names the parameter. At 2fb75ebc every step's norm is read. From an
independent review of 2fb75ebc..4eb5d432, on an Apple M1 Pro (CPU), Dec 5, 2026. Tests only.
"""

from __future__ import annotations

import warnings

import pytest
import torch
from torch import nn

import tensorquill


def test_a_single_parameter_follower_whose_gradient_turns_sparse_keeps_its_norm():
    torch.manual_seed(0)
    lin, emb = nn.Linear(4, 1), nn.Embedding(10, 4)
    model = nn.ModuleDict({"lin": lin, "emb": emb})
    lead = torch.optim.SGD(lin.parameters(), lr=0.01)
    follower = torch.optim.SGD([emb.weight], lr=0.01)  # SGD steps sparse gradients too
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, heartbeat_seconds=None)
    wanted = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for step in range(10):
            emb.sparse = step >= 5
            lin(emb(torch.randint(0, 10, (8,)))).pow(2).mean().backward()
            grad = emb.weight.grad
            wanted.append(float(torch.linalg.vector_norm(grad.coalesce().values() if grad.is_sparse else grad)))
            lead.step()
            follower.step()
            lead.zero_grad()
            follower.zero_grad()
        session.close()
    got = [r["grad_norms"].get("emb.weight") for r in sink.records if "step" in r]
    assert got == pytest.approx(wanted, rel=1e-5)
