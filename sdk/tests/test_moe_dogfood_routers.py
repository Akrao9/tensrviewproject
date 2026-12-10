"""`examples/moe_dogfood.py`'s Granite routers and its planted collapse, on stand-ins of each layout the router
registry reads for Granite-MoE (no transformers needed): transformers 5.13 to 5.20, whose `GraniteMoeTopKRouter`
returns `(indices, weights, logits)`; 5.21 and later, `(logits, weights, indices)`; and 4.46 to 5.12, where the router
is the `nn.Linear` at `block_sparse_moe.router.layer` inside `GraniteMoeTopKGating`, whose output is its logits.

`granite_routers` took `indices=lambda out: out[2]`, right on 5.21 and later only: on 5.13 to 5.20 that element is the
logits and the router was refused, and on 5.12 and earlier the router class did not exist. `install_collapse` unpacked
the 5.21 layout only. Each layout is held here: every router counted as the model routed, its token entropy read,
and the collapse forcing experts 1 to top_k.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import tensorquill

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

import moe_dogfood

GRANITE = "transformers.models.granitemoe.modeling_granitemoe"
E, K, H, LAYERS = 8, 2, 16, 3
LAYOUTS = ["5.13", "5.21", "5.12"]


def _named(cls, name):
    cls.__module__ = GRANITE
    cls.__qualname__ = cls.__name__ = name
    return cls


class _Router(nn.Module):
    """The router class of 5.13 and later; `layout` picks the order of its output."""

    def __init__(self, layout: str) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(E, H))
        self.num_experts, self.top_k, self.layout = E, K, layout

    def forward(self, x):
        logits = F.linear(x, self.weight).float()
        top_v, top_i = logits.topk(K, dim=-1)
        weights = top_v.softmax(-1)
        return (top_i, weights, logits) if self.layout == "5.13" else (logits, weights, top_i)


class _Gating(nn.Module):
    """`GraniteMoeTopKGating` of 4.46 to 5.12: the top-k of its `.layer`'s logits."""

    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(H, E, bias=False)
        self.top_k = K

    def forward(self, x):
        top_v, top_i = self.layer(x).float().topk(K, dim=-1)
        return top_i, top_v.softmax(-1)


TopKRouter = _named(type("GraniteMoeTopKRouter", (_Router,), {}), "GraniteMoeTopKRouter")
TopKGating = _named(type("GraniteMoeTopKGating", (_Gating,), {}), "GraniteMoeTopKGating")


class _Moe(nn.Module):
    """The block: reads the chosen ids and weights from its router's output as that layout's block does, and keeps
    them, so a test can count what the model routed."""

    def __init__(self, layout: str) -> None:
        super().__init__()
        self.layout = layout
        self.router = TopKGating() if layout == "5.12" else TopKRouter(layout)
        self.experts = nn.ModuleList(nn.Linear(H, H) for _ in range(E))
        self.chosen: list[torch.Tensor] = []

    def forward(self, x):
        out = self.router(x)
        if self.layout == "5.12":
            ids, weights = out
        elif self.layout == "5.13":
            ids, weights, _ = out
        else:
            _, weights, ids = out
        self.chosen.append(ids.detach().reshape(-1).clone())
        stacked = torch.stack([expert(x) for expert in self.experts], -2)
        picked = stacked.gather(-2, ids[..., None].expand(*ids.shape, H))
        return (picked * weights[..., None]).sum(-2)


class _Layer(nn.Module):
    def __init__(self, layout: str) -> None:
        super().__init__()
        self.block_sparse_moe = _Moe(layout)


class _Base(nn.Module):
    def __init__(self, layout: str) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_Layer(layout) for _ in range(LAYERS))

    def forward(self, x):
        for layer in self.layers:
            x = x + layer.block_sparse_moe(x)
        return x


class _ForCausalLM(nn.Module):
    def __init__(self, layout: str) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(num_local_experts=E, num_experts_per_tok=K, num_hidden_layers=LAYERS)
        self.model = _Base(layout)
        self.head = nn.Linear(H, 1)

    def forward(self, x):
        return self.head(self.model(x)).pow(2).mean()


GraniteMoeForCausalLM = _named(type("GraniteMoeForCausalLM", (_ForCausalLM,), {}), "GraniteMoeForCausalLM")


def _model(layout: str) -> nn.Module:
    torch.manual_seed(0)
    return GraniteMoeForCausalLM(layout)


def _train(model, routers, steps=3, between=None):
    sink = tensorquill.MemorySink()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    data = torch.Generator().manual_seed(1)
    session = tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None, stack_seconds=None,
                               routers=routers, token_entropy=True)
    try:
        for step in range(steps):
            if between is not None:
                between(step)
            optimizer.zero_grad()
            model(torch.randn(2, 16, H, generator=data)).backward()
            optimizer.step()
    finally:
        session.close()
    return sink.records


@pytest.mark.parametrize("layout", LAYOUTS)
def test_granite_routers_counts_every_router_as_the_model_routed_and_reads_its_token_entropy(layout):
    model = _model(layout)
    routers = moe_dogfood.granite_routers(model)
    suffix = ".block_sparse_moe.router.layer" if layout == "5.12" else ".block_sparse_moe.router"
    assert list(routers) == [f"model.layers.{i}{suffix}" for i in range(LAYERS)]
    assert all((spec.n_experts, spec.top_k) == (E, K) for spec in routers.values())
    records = _train(model, routers)
    assert len(records) == 3
    for i in range(LAYERS):
        chosen = model.model.layers[i].block_sparse_moe.chosen
        want = [torch.bincount(ids, minlength=E).tolist() for ids in chosen]
        assert [r["moe"][f"model.layers.{i}{suffix}"] for r in records] == want
    for record in records:
        assert "moe_refused" not in record and "token_entropy_refused" not in record
        assert set(record["token_entropy"]) == set(routers)
        assert all(entry["tokens"] == 32 for entry in record["token_entropy"].values())


@pytest.mark.parametrize("layout", LAYOUTS)
def test_install_collapse_forces_experts_one_to_top_k_on_every_layout(layout):
    model = _model(layout)
    routers = moe_dogfood.granite_routers(model)
    name = list(routers)[1]
    flag, handle = moe_dogfood.install_collapse(model.get_submodule(name), routers[name].top_k)
    try:
        records = _train(model, routers, steps=4, between=lambda step: flag.fill_(step >= 2))
    finally:
        handle.remove()
    assert all("moe_refused" not in r for r in records)
    forced = [32 * K // K] * K + [0] * (E - K)
    assert [r["moe"][name] for r in records[2:]] == [forced, forced]
    assert all(r["moe"][name] != forced for r in records[:2])
    chosen = model.model.layers[1].block_sparse_moe.chosen
    assert all(sorted(set(ids.tolist())) == list(range(K)) for ids in chosen[2:])


def test_a_model_that_is_not_a_granite_moe_the_registry_reads_is_refused_by_granite_routers():
    other = nn.Linear(4, 4)
    with pytest.raises(RuntimeError, match="not a Granite-MoE"):
        moe_dogfood.granite_routers(other)
