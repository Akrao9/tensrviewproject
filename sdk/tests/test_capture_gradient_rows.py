"""What the ring holds for gradients: only the signals that are on (lane AD3), and a bounded cache of
on-device index tensors for partial gradient sets (lane V1, C13).
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

import tensorquill

# ==== Lane AD3 (wave AD) ==========================================================================
# The ring allocates no gradient rows in the router-only mode, and two columns without the weight
# check. Every test here failed on `eb5a71b` and passes with the lane's change.
# --- Router counting in proportion to the assignments ----------------------------------------------
from tensorquill.capture import Router  # noqa: E402


TOKENS, E, K = 120, 64, 4  # experts by assignments is 30,720 entries; the logits are 7,680


class _Gate(nn.Module):
    def __init__(self, make) -> None:
        super().__init__()
        self.w = nn.Linear(16, E, bias=False)
        self.make = make

    def forward(self, x):
        return self.make(self.w(x))


class _Net(nn.Module):
    def __init__(self, make) -> None:
        super().__init__()
        self.embed = nn.Linear(4, 16)
        self.router = _Gate(make)
        self.head = nn.Linear(16, 1)

    def forward(self, x):
        hidden = self.embed(x)
        self.router(hidden)
        return self.head(hidden).pow(2).mean()


# --- The ring allocates only the signals that are on -----------------------------------------------


class _Two(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(4, 4), nn.ReLU()) for _ in range(2)])
        self.out = nn.Linear(4, 1)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.out(x).pow(2).mean()


def _router_net():
    torch.manual_seed(0)
    return _Net(lambda logits: logits)


def _router_steps(model, n):
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(n):
        model(torch.randn(6, 20, 4)).backward()
        opt.step()
        opt.zero_grad()


ROUTER = {"router": Router(E, K)}


def test_the_router_only_mode_makes_no_gradient_rows_in_the_ring():
    model = _router_net()
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=8, capture="routers", routers=ROUTER)
    assert session._ring_grad is None  # before: 8 rows of four floats for each of 5 parameters
    _router_steps(model, 3)
    assert session._ring_grad is None
    session.close()
    assert [r["step"] for r in sink.records] == [0, 1, 2]
    assert all(r["grad_norms"] == {} and r["grad_norm"] is None and "weight_norms" not in r for r in sink.records)
    assert all(sum(r["moe"]["router"]) == TOKENS * K for r in sink.records)


def test_gradients_read_by_hand_in_the_router_only_mode_are_still_recorded():
    model = _router_net()
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=4, capture="routers", routers=ROUTER, auto_step=False)
    assert session._ring_grad is None
    for step in range(3):
        model(torch.randn(6, 20, 4)).backward()
        if step == 1:
            session.record_grads()
        session.step()
        model.zero_grad()
    assert session._ring_grad is not None and session._ring_grad.shape == (4, 5, 2)
    session.close()
    records = sink.records
    assert [bool(r["grad_norms"]) for r in records] == [False, True, False]
    expected = {"embed.weight", "embed.bias", "head.weight", "head.bias"}  # the router's output is not in the loss
    assert set(records[1]["grad_norms"]) == expected and records[1]["grad_norm"] > 0


def test_gradients_without_the_weight_check_take_two_columns_and_read_as_before():
    model = _Two()
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=3, grads=True, weights=False, layers="blocks")
    assert session._ring_grad.shape == (3, 6, 2) and session._grad.shape == (6, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    norms = []
    for _ in range(5):
        model(torch.randn(3, 4)).backward()
        norms.append({n: float(p.grad.norm()) for n, p in model.named_parameters()})
        opt.step()
        opt.zero_grad()
    session.close()
    assert [r["step"] for r in sink.records] == list(range(5))
    for record, expected in zip(sink.records, norms):
        assert record["grad_norms"] == pytest.approx(expected, rel=1e-6)
        assert "weight_norms" not in record and set(record["layers"]) == {"blocks.0", "blocks.1"}


# --- Item 7 (contract part 7): `layers_not_read` and `moe_source` on the record ---------------------





# ==== Lane V1 (wave V): C13 =======================================================================
# C13: the cache of on-device index tensors for partial gradient sets is bounded. Failed on `main`
# at 66b52d7.


# --- C13: the on-device index cache ------------------------------------------------------------------


class Eight(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ps = nn.ParameterList([nn.Parameter(torch.full((3,), float(i + 1))) for i in range(8)])


def test_the_index_cache_for_partial_gradient_sets_is_bounded_and_norms_stay_right():
    model = Eight()
    session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1000, auto_step=False, weights=False)
    for mask in range(1, 255):  # every nonempty proper subset of eight parameters
        for i, p in enumerate(model.ps):
            p.grad = torch.full((3,), float(i + 1)) if mask >> i & 1 else None
        session.record_grads()
        expected = [math_norm(i) if mask >> i & 1 else 0.0 for i in range(8)]
        got = session._grad[:, 0].tolist()
        assert got == pytest.approx(expected), mask
        assert session._grad[:, 1].tolist() == [1.0 if mask >> i & 1 else 0.0 for i in range(8)]
    retained = sum(t.numel() for t in session._grad_idx_cache.values())
    session.close()
    # 254 index tensors of 1,016 entries on main; a bounded few now.
    assert len(session._grad_idx_cache) <= 32
    assert retained <= 32 * 7


def math_norm(i: int) -> float:
    return float(torch.linalg.vector_norm(torch.full((3,), float(i + 1))))
