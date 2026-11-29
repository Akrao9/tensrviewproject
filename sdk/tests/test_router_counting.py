"""How a router's choices are counted: a bool routing map read as it routes (lane U1, F1), counting in
proportion to the assignments (lane AD3), and no per-router tensor of expert ids kept (lane AF-B).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill.sink import JsonlSink


# ==== Lane U1: F1 =================================================================================
# Each test failed on `main` at 1767a4a and passes with the lane's change in `capture.py`.


# --- F1, decided by the author: option (a), the bool routing map is read -------------------------


def _drop(routing_probs, routing_map, topk, capacity_factor, drop_policy, pad_to_capacity):
    """Megatron's `apply_router_token_dropping` (moe_utils.py), as in the reference clone; the plan's
    F1 stand-in (`f1-megatron-capacity-drop.py`). Megatron itself is not installed here."""
    import math

    num_tokens, num_experts = routing_probs.shape
    capacity = math.ceil((num_tokens * topk / num_experts) * capacity_factor)
    if capacity > num_tokens:
        capacity_mask = torch.ones_like(routing_probs).bool()
    elif drop_policy == "probs":
        _, keep = torch.topk(routing_probs, k=capacity, dim=0, sorted=False)
        capacity_mask = torch.zeros_like(routing_probs).scatter(0, keep, 1).bool()
    else:
        _, keep = torch.topk(routing_map.int(), k=capacity, dim=0, sorted=False)
        capacity_mask = torch.zeros_like(routing_probs).scatter(0, keep, 1).bool()
    final_map = capacity_mask if pad_to_capacity else torch.logical_and(routing_map, capacity_mask)
    return routing_probs * final_map, final_map


class MegatronStyleRouter(nn.Module):
    """Megatron's `TopKRouter` routing with a capacity factor: returns `(probs, routing_map)`."""

    def __init__(self, logits, topk=2, capacity_factor=1.0, policy="probs", pad=False, extra_logits=False):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(logits.shape[1], 8))
        self.fixed = logits
        self.topk, self.cf, self.policy, self.pad, self.extra = topk, capacity_factor, policy, pad, extra_logits
        self.last = None

    def forward(self, x):
        logits = x @ self.weight.t() + self.fixed
        scores = torch.softmax(logits, dim=-1)
        top_p, top_i = scores.topk(self.topk, dim=-1)
        probs = torch.zeros_like(scores).scatter(1, top_i, top_p)
        routing_map = torch.zeros_like(scores, dtype=torch.bool).scatter(1, top_i, True)
        probs, routing_map = _drop(probs, routing_map, self.topk, self.cf, self.policy, self.pad)
        self.last = (probs.detach().clone(), routing_map.clone())
        return (logits, probs, routing_map) if self.extra else (probs, routing_map)


class MoELayer(nn.Module):
    def __init__(self, router):
        super().__init__()
        self.router = router
        self.out = nn.Linear(8, 8)

    def forward(self, x):
        probs = self.router(x)[-2]
        return self.out(x) * probs.sum(-1, keepdim=True)


def _routed(router: nn.Module, x: torch.Tensor, *, backend: str | None = None, hooked: bool = True) -> list[int] | None:
    torch._dynamo.reset()
    model = MoELayer(router)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1, routers={"router": tensorquill.Router(4, 2)}) if hooked else None
    forward = model if backend is None else torch.compile(model, backend=backend)
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    try:
        forward(x).pow(2).mean().backward()
        opt.step()
        if session is not None:
            session.close()
    finally:
        torch._dynamo.reset()
    return sink.records[0]["moe"]["router"] if hooked else None


def _f1_cases() -> dict[str, tuple[nn.Module, torch.Tensor]]:
    torch.manual_seed(0)
    cases = {
        "two-tokens-capacity-1": (
            MegatronStyleRouter(torch.tensor([[4.0, 3.0, 0.0, 0.0], [3.5, 2.5, 0.0, 0.0]])), torch.zeros(2, 8)),
        "partial-drop": (MegatronStyleRouter(torch.tensor(
            [[4.0, 3.0, 0.0, 0.0], [3.5, 0.0, 2.5, 0.0], [0.0, 0.0, 3.0, 2.0], [0.0, 3.0, 0.0, 2.5]]),
            capacity_factor=0.5), torch.zeros(4, 8)),
    }
    xs = torch.randn(64, 8)
    for policy in ("probs", "position"):
        for pad in (False, True):
            cases[f"64-{policy}{'-padded' if pad else ''}"] = (
                MegatronStyleRouter(torch.randn(64, 4) * 2, policy=policy, pad=pad), xs)
    cases["64-no-drop"] = (MegatronStyleRouter(torch.randn(64, 4) * 2, capacity_factor=100.0), xs)
    return cases


# The two cases the plan's F1 entry lists that do not depend on random numbers. The 64-token cases
# are checked against the router's own map; `f1-megatron-capacity-drop.py` (in the session notes) gives
# the plan's numbers for them: [24, 32, 32, 32], [32, 32, 28, 32], [29, 32, 32, 31] padded, no change
# with no capacity limit.
F1_EXPECTED = {"two-tokens-capacity-1": [1, 1, 0, 0], "partial-drop": [1, 1, 1, 1]}


@pytest.mark.parametrize("case", ["two-tokens-capacity-1", "partial-drop", "64-probs", "64-probs-padded",
                                  "64-position", "64-position-padded", "64-no-drop"])
def test_a_megatron_style_router_is_counted_as_its_routing_map_routes(case):
    router, x = _f1_cases()[case]
    counted = _routed(router, x)
    probs, routing_map = router.last
    assert counted == (probs != 0).sum(0).tolist()  # the map's entries whose probability is not zero
    if not case.endswith("padded"):
        assert counted == routing_map.sum(0).tolist()
    if case in F1_EXPECTED:
        assert counted == F1_EXPECTED[case]


def test_every_one_of_the_121_two_token_maps_is_counted_as_it_routes():
    """CORRECTNESS_AUDIT.md's script (`router121.py`): every map of two tokens over four experts with at
    most two assignments a token, the empty token and the token with one assignment included. Before,
    36 of 36 full maps matched and 0 of 85 with fewer assignments."""
    from collections import Counter
    from itertools import combinations, product

    class Gate(nn.Module):
        def forward(self, weights):
            return weights, weights > 0

    model = nn.Sequential(Gate())
    model.register_parameter("scale", nn.Parameter(torch.ones(())))
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, routers={"0": tensorquill.Router(4, top_k=2)}, sink=sink, auto_step=False)
    choices = [indices for size in range(3) for indices in combinations(range(4), size)]
    expected = {}
    for step, rows in enumerate(product(choices, repeat=2), start=1):
        weights = torch.zeros(2, 4)
        for token, experts in enumerate(rows):
            for expert in experts:
                weights[token, expert] = 1
        model(weights)
        session.step(step=step)
        expected[step] = [sum(expert in row for row in rows) for expert in range(4)]
    session.close()
    matched = Counter(record["moe"]["0"] == expected[record["step"]] for record in sink.records)
    assert matched == Counter({True: 121})


class MaskOverExperts(nn.Module):
    def forward(self, x):
        logits = x[:, :4]
        return logits, torch.tensor([True, False, True, False])  # one flag per expert, not per token


def test_a_mask_over_the_experts_alone_is_not_taken_for_a_routing_map():
    model = nn.Sequential(MaskOverExperts())
    model.register_parameter("scale", nn.Parameter(torch.ones(())))
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, routers={"0": tensorquill.Router(4, top_k=1)}, sink=sink, auto_step=False)
    model(torch.tensor([[0.0, 3.0, 1.0, 0.0, 9.0], [2.0, 0.0, 0.0, 1.0, 9.0], [0.0, 0.0, 0.0, 5.0, 9.0]]))
    session.step()
    session.close()
    assert sink.records[0]["moe"]["0"] == [1, 1, 0, 1]  # the top-1 of the logits, as before


def test_with_logits_before_the_probabilities_the_logits_are_paired_and_padding_is_counted():
    """The documented limit: the paired float is the first of the map's shape. Logits are never zero,
    so with `pad_to_capacity` the padding is counted, as the map holds it."""
    torch.manual_seed(0)
    router = MegatronStyleRouter(torch.randn(64, 4) * 2, pad=True, extra_logits=True)
    counted = _routed(router, torch.randn(64, 8))
    probs, routing_map = router.last
    assert counted == routing_map.sum(0).tolist() != (probs != 0).sum(0).tolist()


def test_a_routing_map_on_another_device_is_refused_as_any_output_there_is():
    class MetaMap(nn.Module):
        def forward(self, x):
            probs = torch.softmax(x[:, :4], dim=-1)
            return probs, torch.ones(x.shape[0], 4, dtype=torch.bool, device="meta")

    model = nn.Sequential(MetaMap())
    model.register_parameter("scale", nn.Parameter(torch.ones(())))
    sink = tensorquill.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, routers={"0": tensorquill.Router(4, top_k=1)}, sink=sink, auto_step=False)
        model(torch.randn(3, 8))
        session.step()
        session.close()
    assert "its routing map is on meta" in sink.records[0]["moe_refused"]["0"]


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_a_compiled_megatron_style_router_counts_as_in_eager_mode(backend):
    router, x = _f1_cases()["64-probs-padded"]
    try:
        _routed(router, x, backend=backend, hooked=False)
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"this PyTorch cannot compile the model without TensorQuill: {type(error).__name__}")
    eager = _routed(router, x)
    probs, _ = router.last
    assert _routed(router, x, backend=backend) == eager == (probs != 0).sum(0).tolist()


# ==== Lane AD3 (wave AD) ==========================================================================
# Router counting allocates in proportion to the assignments, not experts by assignments.
# Every test here failed on `eb5a71b` and passes with the lane's change.


MPS = torch.backends.mps.is_available()


DEVICES = ["cpu", pytest.param("mps", marks=pytest.mark.skipif(not MPS, reason="no MPS"))]


# --- Router counting in proportion to the assignments ----------------------------------------------

from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from tensorquill.capture import Router  # noqa: E402


TOKENS, E, K = 120, 64, 4  # experts by assignments is 30,720 entries; the logits are 7,680


class _Largest(TorchDispatchMode):
    """The most elements any op that is not a view made while it was on, and how many outputs of
    `size` elements there were."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.largest, self.size, self.of_size = 0, size, 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if not func.is_view:
            for t in out if isinstance(out, (tuple, list)) else (out,):
                if isinstance(t, torch.Tensor):
                    self.largest = max(self.largest, t.numel())
                    self.of_size += t.numel() == self.size
        return out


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


def _ids_with_none(logits):
    ids = logits.topk(K, dim=-1).indices
    return torch.where(logits[..., :K] > 1.0, torch.full_like(ids, -1), ids)  # some "no route" (-1)


def _routing_map(logits):
    probs = logits.softmax(-1)
    top = probs.topk(K, dim=-1)
    weights = torch.zeros_like(probs).scatter(-1, top.indices, top.values)
    weights = torch.where(weights < 0.02, torch.zeros_like(weights), weights)  # some routed with weight 0
    return weights, torch.zeros_like(probs, dtype=torch.bool).scatter(-1, top.indices, True)


PATHS = {
    "logits": (lambda logits: logits, None),
    "integer ids": (_ids_with_none, None),
    "indices=": (lambda logits: (logits, logits.topk(K, dim=-1).indices.to(torch.int32)),
                 lambda out: out[1]),
    "routing map": (_routing_map, None),
}


def _expected(outputs, path):
    """The counts the hook made before lane AD3, from the outputs it saw: experts by assignments."""
    total, unassigned, left_out = torch.zeros(E, dtype=torch.int64), 0, torch.zeros(E, dtype=torch.int64)
    for out in outputs:
        if path == "routing map":
            weights, routing = out
            total += (routing & (weights != 0)).reshape(-1, E).sum(0)
            left_out += (routing & (weights == 0)).reshape(-1, E).sum(0)
            continue
        ids = out.topk(K, dim=-1).indices if path == "logits" else out[1] if path == "indices=" else out
        flat = ids.reshape(-1, 1).long()
        total += (flat == torch.arange(E)).sum(0)
        unassigned += int((flat < 0).sum())
    return total.tolist(), unassigned, left_out.tolist()


def _count(path, device, backend, steps=3):
    make, indices = PATHS[path]
    torch.manual_seed(0)
    model = _Net(make).to(device)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=steps, capture="routers",
                               routers={"router": Router(E, K, indices=indices)})
    seen: list = []
    largest = _Largest(TOKENS * E)
    nodes: list[int] = []

    def keep(module, args, output):
        seen.append(tuple(t.detach().cpu() for t in output) if isinstance(output, tuple) else output.detach().cpu())

    handles = []
    if backend is None:
        def enter(*_):
            largest.__enter__()  # returns None, so the output is left as it is

        def leave(*_):
            largest.__exit__(None, None, None)

        handles.append(model.router.register_forward_hook(enter, prepend=True))
        handles.append(model.router.register_forward_hook(leave))
        handles.append(model.router.register_forward_hook(keep))  # after `leave`: its copy is not counted
        stepped = model
    else:
        def record(gm, example_inputs):
            for node in gm.graph.nodes:
                value = node.meta.get("example_value")
                if node.op == "call_function" or node.op == "call_method":
                    for t in value if isinstance(value, (tuple, list)) else (value,):
                        if isinstance(t, torch.Tensor):
                            nodes.append(t.numel())
            return gm.forward

        handles.append(model.router.register_forward_hook(keep))
        stepped = torch.compile(model, backend=record if backend == "graph" else backend)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    for _ in range(steps):
        optimizer.zero_grad()
        stepped(torch.randn(6, 20, 4, device=device)).backward()
        optimizer.step()
    for h in handles:
        h.remove()
    session.close()
    if path == "indices=":
        seen = [(None, out) for out in [s[1] for s in seen]]
    return sink.records, seen, largest, nodes


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("path", list(PATHS))
def test_router_counts_are_as_before_and_no_experts_by_assignments_matrix_is_made(path, device):
    records, seen, largest, _ = _count(path, device, None)
    assert len(records) == 3 and all("moe_refused" not in r for r in records)
    per_step = len(seen) // 3
    for i, record in enumerate(records):
        counts, unassigned, left_out = _expected(seen[i * per_step:(i + 1) * per_step], path)
        assert record["moe"]["router"] == counts
        if path in ("integer ids", "indices="):
            assert record["moe_unassigned"]["router"] == unassigned
        if path == "routing map":
            assert record["moe_left_out"]["router"] == left_out
    if path == "routing map":
        # The map is tokens x experts already: the hook makes two bool masks of that size, not four.
        assert largest.of_size == 2 * 3, largest.of_size
    else:
        # Before, a bool matrix of assignments by experts (TOKENS * K * E = 30,720 entries).
        assert largest.largest <= TOKENS * K * 2, largest.largest


@pytest.mark.parametrize("path", ["logits", "integer ids", "indices="])
def test_compiled_router_counts_are_as_before_and_the_graph_holds_no_experts_by_assignments_matrix(path):
    eager, _, _, _ = _count(path, "cpu", None)
    records, _, _, nodes = _count(path, "cpu", "graph")
    assert [r["moe"]["router"] for r in records] == [r["moe"]["router"] for r in eager]
    assert nodes and max(nodes) < TOKENS * K * E, max(nodes)  # the logits (7,680) are the largest now


def _cost_holds(path, largest):
    if path == "routing map":
        return largest.of_size == 2 * 3  # two map-sized masks a forward, not four
    return largest.largest <= TOKENS * K * 2  # not a matrix of assignments by experts


def _same_counts(records, eager):
    for key in ("moe", "moe_unassigned", "moe_left_out"):
        assert [r.get(key, {}).get("router") for r in records] == [r.get(key, {}).get("router") for r in eager], key


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("path", list(PATHS))
def test_router_counts_under_aot_eager_match_eager_on_every_path(path, device):
    eager, seen, largest, _ = _count(path, device, None)
    records, _, _, _ = _count(path, device, "aot_eager")
    assert len(records) == 3 and all("moe_refused" not in r for r in records)
    _same_counts(records, eager)
    per_step = len(seen) // 3
    assert [r["moe"]["router"] for r in records] == [
        _expected(seen[i * per_step:(i + 1) * per_step], path)[0] for i in range(3)]
    assert _cost_holds(path, largest), (largest.largest, largest.of_size)


def test_router_counts_under_inductor_match_eager_and_make_no_matrix(tmp_path, monkeypatch):
    # A cache of its own: other processes on this machine compile into the shared one at the same time.
    # Its precompiled header is shared too, and another process rebuilding it fails this compile.
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    import torch._inductor.config as inductor_config

    # Set and put back by hand, not with monkeypatch: PyTorch keeps this setting outside the module's
    # `__dict__`, so pytest's undo deletes the attribute, and deleting hides the setting from PyTorch
    # itself. On CI with PyTorch 2.9 and 2.10 every later `torch.compile(backend="inductor")` in the
    # process then failed ("cpp_cache_precompile_headers does not exist"). PyTorch 2.6 has no such setting.
    precompile = getattr(inductor_config, "cpp_cache_precompile_headers", None)
    if precompile is not None:
        inductor_config.cpp_cache_precompile_headers = False
    try:
        torch._dynamo.reset()
        eager, _, largest, _ = _count("integer ids", "cpu", None)
        records, _, _, _ = _count("integer ids", "cpu", "inductor")
    finally:
        if precompile is not None:
            inductor_config.cpp_cache_precompile_headers = precompile
    _same_counts(records, eager)
    assert _cost_holds("integer ids", largest)


# --- Item 7 (contract part 7): `layers_not_read` and `moe_source` on the record ---------------------





# ==== Lane AF-B (wave AF) =========================================================================
# The per-router device tensor of expert ids that nothing read is gone, and router counts are
# unchanged eager and compiled.


class _Moe(nn.Module):
    """A small model with a router, a BatchNorm and a Dropout: modes, statistics and the RNG."""

    def __init__(self) -> None:
        super().__init__()
        self.inp = nn.Linear(6, 8)
        self.norm = nn.BatchNorm1d(8)
        self.drop = nn.Dropout(0.3)
        self.router = nn.Linear(8, 4)
        self.experts = nn.ModuleList(nn.Linear(8, 8) for _ in range(4))
        self.out = nn.Linear(8, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(torch.relu(self.norm(self.inp(x))))
        choice = self.router(h).argmax(-1)
        mixed = torch.stack([e(h) for e in self.experts], 1)
        h = mixed[torch.arange(h.shape[0]), choice]
        return self.out(h)


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ---- the per-router tensor of expert ids -----------------------------------------------------


def test_no_per_router_expert_id_tensor_is_kept(tmp_path):
    session = tensorquill.init(_Moe(), run_id="ids", sink=JsonlSink(tmp_path / "ids.jsonl"),
                               heartbeat_seconds=None, routers={"router": tensorquill.Router(4, top_k=1)})
    try:
        assert not hasattr(session, "_expert_ids")
    finally:
        session.close()


@pytest.mark.parametrize("backend", [None, "eager", "aot_eager"])
def test_router_counts_eager_and_compiled_after_the_removal(tmp_path, backend):
    """Counts equal the router's own choices, eager and compiled, with no recompile across steps."""
    import torch._dynamo

    torch._dynamo.reset()
    torch.manual_seed(0)
    model = _Moe()
    path = tmp_path / f"c-{backend}.jsonl"
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = tensorquill.init(model, run_id="c", every=3, sink=JsonlSink(path), heartbeat_seconds=None,
                               routers={"router": tensorquill.Router(4, top_k=1)})
    run = model if backend is None else torch.compile(model, backend=backend)
    from torch._dynamo.utils import counters

    counters.clear()
    for _ in range(6):
        opt.zero_grad()
        run(torch.randn(8, 6)).sum().backward()
        opt.step()
    session.close()
    records = _records(path)
    assert [r["step"] for r in records] == list(range(6))
    for record in records:
        assert sum(record["moe"]["router"]) == 8
    if backend is not None:
        assert counters["stats"]["unique_graphs"] <= 2


# ---- Wave AG, AUD-1: a model trained in eval mode with reentrant checkpointing ---------------

