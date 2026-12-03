"""A router whose expert ids do not fit its declared `top_k`, or whose `top_k` is above its
experts, is refused with a reason, on every path (C06 and L19), and training goes on untouched.
"""

from __future__ import annotations

import warnings

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill.capture import Router

from test_router_guard import COMPILED, EXPERTS, TOP_K, Emits, _refused, _routed, _run
from _said import nothing_said


# ==== Lane X1 (wave X): C06, its open part ========================================================
# C06, its open part: the length check on a router's expert ids took any whole multiple of the
# tokens, whatever `top_k` said. Now the ids must number the tokens times the declared `top_k`;
# any other count refuses the router with a reason that names both, on the default integer path
# and the `indices=` path alike. Never a raise, and the same under `torch.compile`. The one exception
# this file used to guard (on the default integer path a declared `top_k` above `n_experts` was
# only written down, and the router counted as before) is gone: lane Y1 refuses that router too
# (its tests below, from lane Y1), and the guard test was removed when wave Y was merged.
# Written before the fix; each test says whether it failed there (fail-before) or guards behaviour
# the fix must keep (guard).


# --- C06: expert ids counted against the tokens and the declared top_k ----------------------------

N_EXPERTS = 4


class IdsRouter(nn.Module):
    """A router whose output is (logits, ids), with the ids the test sets (one row per token)."""

    def __init__(self, ids: list[list[int]]) -> None:
        super().__init__()
        self.register_buffer("ids", torch.tensor(ids, dtype=torch.int64))
        self.proj = nn.Linear(4, N_EXPERTS)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.proj(h), self.ids.clone()


class OneRouter(nn.Module):
    def __init__(self, router: nn.Module) -> None:
        super().__init__()
        self.inp = nn.Linear(4, 4)
        self.router = router

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        return h.sum() + self.router(h)[0].sum()


def _spec(route: str, top_k: int) -> tensorquill.Router:
    if route == "indices":
        return tensorquill.Router(N_EXPERTS, top_k, indices=lambda out: out[1])
    return tensorquill.Router(N_EXPERTS, top_k)


def _route(ids: list[list[int]], spec: tensorquill.Router, *, backend: str | None = None) -> list[dict]:
    torch.manual_seed(0)
    model = OneRouter(IdsRouter(ids))
    sink = tensorquill.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, sink=sink, every=1, routers={"router": spec})
        run = torch.compile(model, backend=backend, fullgraph=True) if backend else model
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        for _ in range(2):
            opt.zero_grad()
            run(torch.ones(len(ids), 4)).backward()
            opt.step()
        session.close()
    assert session.writer_error is None
    return sink.records


def _refusal_reason(records: list[dict]) -> str | None:
    found = [r["moe_refused"]["router"] for r in records if "router" in r.get("moe_refused", {})]
    return found[0] if found else None


TWO_PER_TOKEN = [[0, 1], [2, 3], [1, 2]]  # three tokens, two ids each


@pytest.mark.parametrize("route", ["default", "indices"])
def test_c06_two_ids_per_token_under_a_declared_top_1_refuse_the_router(route):
    # fail-before: counted as six top-1 assignments of three tokens, with moe_top_k 1.
    records = _route(TWO_PER_TOKEN, _spec(route, 1))
    why = _refusal_reason(records)
    assert why is not None, [r.get("moe") for r in records]
    assert "6 expert ids for the 3 tokens" in why and "top_k is 1" in why, why
    assert "; " not in why
    assert "tensorquill.Router(4, 2" in why, why  # the fix names the top_k the ids show
    assert not any("router" in r.get("moe", {}) for r in records)


@pytest.mark.parametrize("route", ["default", "indices"])
@pytest.mark.parametrize("top_k", [3, 4])
def test_c06_fewer_ids_per_token_than_the_declared_top_k_refuse_the_router(route, top_k):
    # fail-before: two ids a token, counted under a declared top_k of 3 or 4.
    why = _refusal_reason(_route(TWO_PER_TOKEN, _spec(route, top_k)))
    assert why is not None
    assert f"top_k is {top_k}" in why and "2 for each" in why, why


@pytest.mark.parametrize("route", ["default", "indices"])
def test_c06_one_id_per_token_under_a_declared_top_2_refuses_the_router(route):
    # fail-before: the share detectors would read top-2 limits over top-1 counts.
    why = _refusal_reason(_route([[0], [1], [3], [2]], _spec(route, 2)))
    assert why is not None and "top_k is 2" in why and "1 for each" in why, why


@pytest.mark.parametrize("route", ["default", "indices"])
@pytest.mark.parametrize("ids,top_k,counts", [
    ([[0], [1], [1], [3]], 1, [1, 2, 0, 1]),
    ([[0, 1], [2, 3], [1, 2]], 2, [1, 2, 2, 1]),
])
def test_c06_guard_ids_that_match_the_declared_top_k_are_counted(route, ids, top_k, counts):
    records = _route(ids, _spec(route, top_k))
    assert _refusal_reason(records) is None
    assert [r["moe"]["router"] for r in records] == [counts, counts]
    assert all(r["moe_top_k"] == {"router": top_k} for r in records)


def test_c06_guard_a_count_that_is_no_multiple_of_the_tokens_keeps_its_reason():
    # guard: three ids for two tokens is no whole multiple; the reason stays as it was worded.
    why = _refusal_reason(_route_flat([0, 1, 2], tokens=2))
    assert why is not None and "which is not expert indices for the 2 tokens" in why, why


class FlatIdsRouter(nn.Module):
    def __init__(self, ids: list[int]) -> None:
        super().__init__()
        self.register_buffer("ids", torch.tensor(ids, dtype=torch.int64))
        self.proj = nn.Linear(4, N_EXPERTS)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.proj(h), self.ids.clone()


def _route_flat(ids: list[int], tokens: int) -> list[dict]:
    torch.manual_seed(0)
    model = OneRouter(FlatIdsRouter(ids))
    sink = tensorquill.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tensorquill.init(model, sink=sink, every=1, routers={"router": N_EXPERTS}):
            model(torch.ones(tokens, 4)).backward()
            torch.optim.SGD(model.parameters(), lr=0.01).step()
    return sink.records


def test_c06_a_mismatch_raises_nothing_under_warnings_as_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = OneRouter(IdsRouter(TWO_PER_TOKEN))
        sink = tensorquill.MemorySink()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        with tensorquill.init(model, sink=sink, every=1, routers={"router": N_EXPERTS}):
            for _ in range(2):
                opt.zero_grad()
                model(torch.ones(3, 4)).backward()
                opt.step()
    assert _refusal_reason(sink.records) is not None


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_c06_compiled_refuses_a_mismatch_as_eager_does(backend):
    # fail-before. Shapes only, so `fullgraph=True` holds: a graph break in the hook fails here.
    torch._dynamo.reset()
    try:
        torch.compile(OneRouter(IdsRouter(TWO_PER_TOKEN)), backend=backend, fullgraph=True)(torch.ones(3, 4))
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"this PyTorch cannot compile the model without TensorQuill: {type(error).__name__}")
    torch._dynamo.reset()
    eager = _refusal_reason(_route(TWO_PER_TOKEN, _spec("default", 1)))
    torch._dynamo.reset()
    compiled = _refusal_reason(_route(TWO_PER_TOKEN, _spec("default", 1), backend=backend))
    torch._dynamo.reset()
    counted = _route(TWO_PER_TOKEN, _spec("default", 2), backend=backend)
    torch._dynamo.reset()
    assert compiled == eager and compiled is not None
    assert _refusal_reason(counted) is None and counted[0]["moe"]["router"] == [1, 2, 2, 1]


def test_c06_an_indices_router_under_a_top_k_above_its_experts_is_refused():
    # fail-before: the `indices=` path has no exception.
    why = _refusal_reason(_route(TWO_PER_TOKEN, _spec("indices", N_EXPERTS + 1)))
    assert why is not None and f"top_k is {N_EXPERTS + 1}" in why, why


def test_c06_more_ids_a_token_than_experts_get_the_usual_fix_not_a_top_k_above_the_experts():
    # fail-before. Five ids a token for four experts: no Router(4, 5) would be counted on the
    # `indices=` path, so the fix offered is the usual one.
    ids = [[0, 1, 2, 3, 0], [1, 2, 3, 0, 1]]
    why = _refusal_reason(_route(ids, _spec("indices", 1)))
    assert why is not None and "5 for each" in why, why
    assert "Router(4, 5" not in why and "change its indices= function" in why, why


# ==== Lane Y1 (capture): C06's last case ==========================================================
# C06: on the default path, where a router's first integer tensor is taken as the chosen expert
# indices, a declared `top_k` above `n_experts` was counted (only written down as `moe_top_k`). No
# router chooses more distinct experts per token than it has, and the share detectors judge an
# expert's share against `1 / top_k`, so the router is now refused with the reason the logits path
# already gives, and training goes on untouched. A valid `top_k` counts as before.


ABOVE_FIX = (
    "To count it, pass routers={'router': tensorquill.Router(n_experts, top_k)} with its number of experts "
    "and a top_k of at most that number"
)


# --- C06: a declared top_k above the experts on the default integer path ---------------------------


@COMPILED
@pytest.mark.parametrize(
    "make",
    [
        lambda logits: logits.topk(TOP_K, dim=-1).indices,
        # As many ids a token as the declared top_k, so the count check alone would pass them.
        lambda logits: torch.cat([logits.topk(EXPERTS, dim=-1).indices, logits.topk(4, dim=-1).indices], dim=-1),
    ],
    ids=["two-ids-a-token", "twelve-ids-a-token"],
)
def test_c06_an_integer_router_whose_top_k_is_above_its_experts_is_refused_with_the_reason(
    tmp_path, make, compile_backend
):
    why = _refused(tmp_path, Emits(make), "router", Router(EXPERTS, 12), compile_backend)
    assert why == f"its top_k is 12 but it has {EXPERTS} experts. {ABOVE_FIX}"


def _train(tmp_path, routers, steps=4, watch=True):
    """The final weights and the losses of four steps of `_run`'s model, watched or not."""
    from test_router_guard import Model

    torch.manual_seed(0)
    model = Model(Emits(lambda logits: logits.topk(TOP_K, dim=-1).indices))
    session = None
    if watch:
        session = tensorquill.init(
            model, run_id="untouched", sink=tensorquill.JsonlSink(tmp_path / "u.jsonl"), routers=routers, every=steps
        )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = model(torch.randn(6, 20, 4))
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    if session is not None:
        session.close()
    return [p.detach().clone() for p in model.parameters()], losses


def test_c06_the_refusal_leaves_training_untouched_and_never_raises(tmp_path):
    with warnings.catch_warnings():
        # As under `python -W error`: the session's warning must not raise into training.
        warnings.simplefilter("error", RuntimeWarning)
        watched, watched_losses = _train(tmp_path, {"router": Router(EXPERTS, 12)})
    plain, plain_losses = _train(tmp_path, {}, watch=False)
    assert watched_losses == plain_losses
    assert all(torch.equal(a, b) for a, b in zip(watched, plain))


@COMPILED
@pytest.mark.parametrize(
    ("make", "spec", "routed"),
    [
        (lambda logits: logits.topk(TOP_K, dim=-1).indices, Router(EXPERTS, TOP_K), 120 * TOP_K),
        (lambda logits: logits.argmax(dim=-1), Router(EXPERTS), 120),
        # top_k equal to the experts is a valid top_k: every expert for every token.
        (lambda logits: logits.topk(EXPERTS, dim=-1).indices, Router(EXPERTS, EXPERTS), 120 * EXPERTS),
    ],
    ids=["top-2", "top-1", "top_k-equal"],
)
def test_c06_a_valid_top_k_is_counted_as_before(tmp_path, make, spec, routed, compile_backend):
    with nothing_said(RuntimeWarning):
        records = _run(tmp_path, Emits(make), {"router": spec}, compile_backend=compile_backend)
    assert _routed(records) == [routed] * 4 and not any("moe_refused" in r for r in records)
    assert all(r["moe_top_k"]["router"] == spec.top_k for r in records)
    assert all(sum(r["moe"]["router"]) == routed for r in records)


# ==== Lane AA1 (wave AA), item 5: L19 =============================================================
# A declared `top_k` above `n_experts` refuses the router on the `indices=` path and on the
# routing-map path too (the section's own comment below says how its tests failed before).


# =============================================================================================
# Item 2. The launch's second read never runs on, or holds up, the writer thread (decision 2).
#
# Before (on `2e2f4dc`): the writer thread made the read itself, waited for at most 5 s, before
# decoding the first block that carried an observation, so a store that hung or failed slowly
# held the writer, and `close()` waited with it. Now the read starts on a thread of its own at the
# end of the first step, and until it returns the records carry `launch: null` (unknown), never the
# launch `init` read, which the second read may replace.







from torch import nn  # noqa: E402

from tensorquill.capture import Router  # noqa: E402

# =============================================================================================
# Item 5. L19: a declared `top_k` above `n_experts` refuses the router on the `indices=` path and on
# the routing-map path too, with C06's reason, as it already did on the default integer path and on
# the top-k-of-logits path. Before (on the commit before this item): both were counted, with `moe_top_k` 12.
from test_router_guard import COMPILED, EXPERTS  # noqa: E402


ABOVE = (
    f"its top_k is 12 but it has {EXPERTS} experts. To count it, pass routers={{'router': "
    "tensorquill.Router(n_experts, top_k)} with its number of experts and a top_k of at most that number"
)


def _twelve_ids(output):
    # Twelve ids for each token: every expert, then four again. The count check alone passes them.
    return torch.cat([output.topk(EXPERTS, dim=-1).indices, output.topk(4, dim=-1).indices], dim=-1)


def _routing_map(logits):
    probs = logits.softmax(dim=-1)
    top = probs.topk(2, dim=-1).indices
    routing_map = torch.zeros_like(probs, dtype=torch.bool).scatter(-1, top, True)
    return probs * routing_map, routing_map


@COMPILED
def test_l19_an_indices_function_under_a_top_k_above_the_experts_is_refused(tmp_path, compile_backend):
    why = _refused(tmp_path, Emits(lambda logits: logits), "router", Router(EXPERTS, 12, indices=_twelve_ids),
                   compile_backend)
    assert why == ABOVE


@COMPILED
def test_l19_a_routing_map_under_a_top_k_above_the_experts_is_refused(tmp_path, compile_backend):
    why = _refused(tmp_path, Emits(_routing_map), "router", Router(EXPERTS, 12), compile_backend)
    assert why == ABOVE


def test_l19_guard_the_same_routers_under_a_top_k_the_experts_allow_are_counted(tmp_path):
    # Controls (pass on the commit before this item too): the refusal is the top_k's, nothing else.
    records = _run(tmp_path / "ids", Emits(lambda logits: logits),
                   {"router": Router(EXPERTS, 2, indices=lambda out: out.topk(2, dim=-1).indices)})
    assert all(r["moe_stats"]["router"]["routed_tokens"] == 240 for r in records)
    records = _run(tmp_path / "map", Emits(_routing_map), {"router": Router(EXPERTS, 2)})
    assert all(r["moe_stats"]["router"]["routed_tokens"] == 240 and r["moe_top_k"]["router"] == 2 for r in records)


# --- An expert count or a top_k below 1 is refused at init ------------------------------------------


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (tensorquill.Router(-4, 1), "routers['router']: n_experts must be an integer of 1 or more, not -4"),
        (tensorquill.Router(0, 1), "routers['router']: n_experts must be an integer of 1 or more, not 0"),
        (tensorquill.Router(N_EXPERTS, 0), "routers['router']: top_k must be an integer of 1 or more, not 0"),
        (tensorquill.Router(N_EXPERTS, -1), "routers['router']: top_k must be an integer of 1 or more, not -1"),
        (tensorquill.Router(True, 1), "routers['router']: n_experts must be an integer of 1 or more, not True"),
        (tensorquill.Router(N_EXPERTS, True), "routers['router']: top_k must be an integer of 1 or more, not True"),
        (tensorquill.Router(4.0, 1), "routers['router']: n_experts must be an integer of 1 or more, not 4.0"),
        (0, "routers['router']: its expert count must be an integer of 1 or more, not 0"),
        (True, "routers['router']: its expert count must be an integer of 1 or more, not True"),
    ],
    ids=["experts-negative", "experts-zero", "top-k-zero", "top-k-negative", "experts-bool", "top-k-bool",
         "experts-float", "count-zero", "count-bool"],
)
def test_an_expert_count_or_top_k_that_is_not_a_whole_number_of_1_or_more_is_refused_at_init(spec, message):
    """`init` refuses a router given by hand whose expert count or `top_k` is not an integer of 1 or more, a bool
    included, with a one-line ValueError before anything is made. Before, a count below 1 raised a torch error from
    inside `init`, and a `top_k` of 0 was written into every record as `moe_top_k`."""
    model = OneRouter(IdsRouter(TWO_PER_TOKEN))
    with pytest.raises(ValueError) as raised:
        tensorquill.init(model, sink=tensorquill.MemorySink(), routers={"router": spec})
    assert str(raised.value) == message
    assert not any(m._forward_hooks for m in model.modules())


def test_an_expert_count_and_top_k_of_1_or_more_are_taken_as_before():
    """Guard: the smallest valid router, one expert at top-1, and a bare count, are taken and counted. So are the
    numbers taken before the check was made: a bare count `int()` reads whole (1.0, "1"), and a `Router` whose
    numbers are integers of another type (a NumPy integer is one; here a class with `__index__`)."""

    class One(int):
        """An integer that is not the built-in type, as a NumPy integer is not."""

    for spec in (tensorquill.Router(1, 1), 1, 1.0, "1", One(1), tensorquill.Router(One(1), One(1))):
        model = OneRouter(nn.Linear(4, 1))
        sink = tensorquill.MemorySink()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            session = tensorquill.init(model, sink=sink, every=1, routers={"router": spec})
            opt = torch.optim.SGD(model.parameters(), lr=0.01)
            opt.zero_grad()
            model(torch.ones(3, 4)).backward()
            opt.step()
            session.close()
        assert sink.records[0]["moe_top_k"] == {"router": 1} and sink.records[0]["moe"]["router"] == [3]
