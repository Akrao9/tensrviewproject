"""Lane W1's capture rows C06 and F1: a router's integer ids outside its experts, and a bool routing map's
entries left out of the counts.

Written first, before the fix, against `main` at 66b52d7. Each test says whether it fails there
(fail-before) or guards behaviour the fix must keep (guard).

- C06: a router's integer ids outside its experts. A negative id is no assignment: not counted,
  not a refusal, and how many there were is recorded (`moe_unassigned`). An id at or above `n_experts` refuses the
  router with a reason. Never a raise. The default integer path and the `indices=` path follow
  the same rule (the `indices=` path refused a -1 before).
- F1: a bool routing map's entries left out of the counts (their paired float is exactly zero)
  are recorded per expert, so Megatron's own count (`routing_map.sum(dim=0)`,
  `token_dispatcher.py:558`) is the recorded count plus the left-out count (`moe_left_out`).
- The author's rule for both fields: an explicit zero whenever the router was counted and the check
  applied (ids checked; a routing map with a paired float checked); no key for a router the check did
  not apply to or that was refused. A missing value, every older record's included, is unknown, not 0.

The record fields are signed off. No server binary is needed.
"""

from __future__ import annotations

import warnings

import pytest
import torch
from torch import nn

import tensorquill


# Record fields, signed off (they travel in `extra_json`; no Arrow or Parquet column):
UNASSIGNED = "moe_unassigned"  # {router: n}: negative ids in the step, no assignment; 0 when ids were checked
LEFT_OUT = "moe_left_out"  # {router: [n per expert]}: map entries left out of `moe`; zeros when the map was checked
EXPERTS = 4


# --- C06: integer ids outside the experts --------------------------------------------------------


class IdsRouter(nn.Module):
    """A router whose output is (logits, ids) with the ids the test sets, one row per token."""

    def __init__(self, ids: list[list[int]]) -> None:
        super().__init__()
        self.register_buffer("ids", torch.tensor(ids, dtype=torch.int64))
        self.proj = nn.Linear(4, EXPERTS)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.proj(h), self.ids.clone()


class OneRouter(nn.Module):
    def __init__(self, router: nn.Module) -> None:
        super().__init__()
        self.inp = nn.Linear(4, 4)
        self.router = router

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        logits = self.router(h)[0]
        return h.sum() + logits.sum()


ROUTES = {
    # The default reads the output's first integer tensor; `indices=` is given the same ids.
    "default": lambda: tensorquill.Router(EXPERTS, 1),
    "indices": lambda: tensorquill.Router(EXPERTS, 1, indices=lambda out: out[1]),
}


def _run(router: nn.Module, spec: tensorquill.Router, steps: int = 2, every: int = 1, backend: str | None = None,
         tokens: int | None = None, fullgraph: bool = False) -> list[dict]:
    torch.manual_seed(0)
    model = OneRouter(router)
    sink = tensorquill.MemorySink()
    tokens = tokens or (router.ids if hasattr(router, "ids") else router.routing).shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, sink=sink, every=every, routers={"router": spec})
        stepped = torch.compile(model, backend=backend, fullgraph=fullgraph) if backend else model
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        for _ in range(steps):
            opt.zero_grad()
            stepped(torch.ones(tokens, 4)).backward()
            opt.step()
        session.close()
    assert session.writer_error is None
    return sink.records


def _refusal(records: list[dict]) -> str | None:
    found = [r["moe_refused"]["router"] for r in records if "router" in r.get("moe_refused", {})]
    return found[0] if found else None


@pytest.mark.parametrize("route", ROUTES)
def test_c06_an_id_at_or_above_n_experts_refuses_the_router(route):
    """The audit's probe: ids [-1, 8] for four experts. Fail-before on the default path (four zero
    counts, no refusal); a guard on `indices=` (refused there already, as outside 0..3)."""
    records = _run(IdsRouter([[-1], [8]]), ROUTES[route]())
    assert [r["step"] for r in records] == [0, 1]
    assert not any("router" in r.get("moe", {}) for r in records), "zeros were recorded for ids no expert has"
    why = _refusal(records)
    assert why is not None, "the router was not refused"


@pytest.mark.parametrize("route", ROUTES)
def test_c06_a_negative_id_is_no_assignment_and_the_rest_are_counted(route):
    """-1 is Megatron's sentinel for no route (`router.py:1002-1019`). Fail-before on `indices=`
    (it refused the router for the -1); a guard on the default path (counted, as here)."""
    records = _run(IdsRouter([[-1], [2], [2], [-1], [0]]), ROUTES[route]())
    assert _refusal(records) is None
    assert [r["moe"]["router"] for r in records] == [[1, 0, 2, 0]] * 2


@pytest.mark.parametrize("route", ROUTES)
def test_c06_how_many_ids_were_no_assignment_is_recorded(route):
    """Fail-before on both paths: nothing records the two -1 ids today."""
    records = _run(IdsRouter([[-1], [2], [2], [-1], [0]]), ROUTES[route]())
    assert [r.get(UNASSIGNED) for r in records] == [{"router": 2}] * 2
    assert not any(LEFT_OUT in r for r in records)  # ids, not a routing map: that check does not apply


@pytest.mark.parametrize("route", ROUTES)
def test_c06_ids_all_in_range_record_an_explicit_zero(route):
    """Fail-before. "Checked and found none" is a result, written as 0, unlike a writer that did not check."""
    records = _run(IdsRouter([[1], [2], [2], [3], [0]]), ROUTES[route]())
    assert [r["moe"]["router"] for r in records] == [[1, 1, 2, 1]] * 2
    assert [r.get(UNASSIGNED) for r in records] == [{"router": 0}] * 2 and _refusal(records) is None


@pytest.mark.parametrize("route", ROUTES)
def test_c06_a_negative_id_and_one_too_high_in_one_step_refuse(route):
    """The refusal wins over the no-assignment count. Fail-before on the default path."""
    records = _run(IdsRouter([[-1], [2], [4], [1]]), ROUTES[route]())
    assert _refusal(records) is not None
    assert not any("router" in r.get("moe", {}) for r in records)
    assert not any("router" in r.get(UNASSIGNED, {}) for r in records)  # a refused router is not counted


def test_c06_an_id_out_of_range_from_a_later_block_refuses_from_that_block():
    """Judged at the flush, from fixed slots the hook fills: the first block is counted, the router
    is refused from the block in which an id reached n_experts. Fail-before (never refused)."""

    class Drifting(IdsRouter):
        calls = 0

        def forward(self, h):
            Drifting.calls += 1
            logits, ids = super().forward(h)
            return logits, ids + EXPERTS if Drifting.calls == 3 else ids

    records = _run(Drifting([[0], [1], [2], [3]]), tensorquill.Router(EXPERTS, 1), steps=4, every=2)
    assert [r["moe"]["router"] for r in records[:2]] == [[1, 1, 1, 1]] * 2
    assert not any("router" in r.get("moe", {}) for r in records[2:])
    assert [r["step"] for r in records if "moe_refused" in r] == [2]


@pytest.mark.parametrize("route", ROUTES)
def test_c06_nothing_raises_under_warnings_as_errors(route):
    """Guard on raising (none on base either); fail-before on the default path's refusal."""
    torch.manual_seed(0)
    model = OneRouter(IdsRouter([[-1], [8]]))
    sink = tensorquill.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        session = tensorquill.init(model, sink=sink, every=1, routers={"router": ROUTES[route]()}, auto_step=False)
        for _ in range(2):
            model(torch.ones(2, 4)).backward()
            session.step()
        session.close()
    assert _refusal(sink.records) is not None


def test_c06_logits_through_top_k_are_counted_as_before():
    """Guard: a router that returns only logits is counted from their top-k. It has no ids to check and no
    routing map, so neither check applies and neither key is written."""

    class Logits(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, EXPERTS)

        def forward(self, h):
            return (self.proj(h),)

    records = _run(Logits(), tensorquill.Router(EXPERTS, 2), tokens=5)
    assert [sum(r["moe"]["router"]) for r in records] == [10, 10]
    assert not any(UNASSIGNED in r or LEFT_OUT in r for r in records) and _refusal(records) is None


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_c06_compiled_counts_and_refuses_as_eager_does(backend):
    """Counted in fixed slots in the hook and judged at the flush, so a compiled run records what an
    eager one does and nothing raises. Compiled with `fullgraph=True`, so a graph break in the hook
    fails here instead of falling back to eager. Fail-before (the unassigned count; the refusal)."""
    torch.manual_seed(0)
    for control in (OneRouter(IdsRouter([[0], [1]])), OneRouter(MapRouter([0, 1], padded=[(0, 2)]))):
        try:
            torch.compile(control, backend=backend, fullgraph=True)(torch.ones(2, 4)).backward()
        except Exception as error:  # noqa: BLE001
            pytest.skip(f"this PyTorch cannot compile the model without TensorQuill: {type(error).__name__}")
        torch._dynamo.reset()
    eager = _run(IdsRouter([[-1], [2], [2], [-1], [0]]), tensorquill.Router(EXPERTS, 1))
    torch._dynamo.reset()
    compiled = _run(IdsRouter([[-1], [2], [2], [-1], [0]]), tensorquill.Router(EXPERTS, 1), backend=backend,
                    fullgraph=True)
    assert [(r["moe"], r.get(UNASSIGNED)) for r in compiled] == [(r["moe"], r.get(UNASSIGNED)) for r in eager]
    assert compiled[0][UNASSIGNED] == {"router": 2}
    torch._dynamo.reset()
    refused = _run(IdsRouter([[-1], [8]]), tensorquill.Router(EXPERTS, 1), backend=backend, fullgraph=True)
    assert _refusal(refused) is not None and not any("router" in r.get("moe", {}) for r in refused)
    torch._dynamo.reset()
    padded = MapRouter([0, 1, 1, 3], padded=[(0, 2), (2, 2), (3, 0)])
    eager_map = _run(padded, tensorquill.Router(EXPERTS, 1))
    torch._dynamo.reset()
    compiled_map = _run(MapRouter([0, 1, 1, 3], padded=[(0, 2), (2, 2), (3, 0)]), tensorquill.Router(EXPERTS, 1),
                        backend=backend, fullgraph=True)
    assert [(r["moe"], r[LEFT_OUT]) for r in compiled_map] == [(r["moe"], r[LEFT_OUT]) for r in eager_map]


# --- F1: the routing map's entries left out ----------------------------------------------------


class MapRouter(nn.Module):
    """Megatron's `TopKRouter` shape: (probs, routing_map), both [tokens, n_experts]. The map routes
    each token to one expert; entries the test pads in have a probability of exactly zero, as
    `pad_to_capacity` leaves them."""

    def __init__(self, routed: list[int], padded: list[tuple[int, int]]) -> None:
        super().__init__()
        tokens = len(routed)
        routing = torch.zeros(tokens, EXPERTS, dtype=torch.bool)
        probs = torch.zeros(tokens, EXPERTS)
        for token, expert in enumerate(routed):
            routing[token, expert] = True
            probs[token, expert] = 1.0
        for token, expert in padded:
            routing[token, expert] = True  # in the map, with a zero probability
        self.register_buffer("routing", routing)
        self.register_buffer("probs", probs)
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, h):
        return self.probs * self.scale, self.routing.clone()


def test_f1_counts_keep_real_assignments():
    """Guard: the author's decision on F1 (lane U1) stands."""
    records = _run(MapRouter([0, 1, 1, 3], padded=[(0, 2), (2, 2), (3, 0)]), tensorquill.Router(EXPERTS, 1))
    assert [r["moe"]["router"] for r in records] == [[1, 2, 0, 1]] * 2


def test_f1_the_map_entries_left_out_are_recorded_per_expert():
    """Fail-before: nothing records the three padded entries. The recorded count plus the left-out
    count is Megatron's own `routing_map.sum(dim=0)`."""
    router = MapRouter([0, 1, 1, 3], padded=[(0, 2), (2, 2), (3, 0)])
    records = _run(router, tensorquill.Router(EXPERTS, 1))
    megatron = router.routing.sum(0).tolist()
    assert [r.get(LEFT_OUT) for r in records] == [{"router": [1, 0, 2, 0]}] * 2
    assert [a + b for a, b in zip(records[0]["moe"]["router"], records[0][LEFT_OUT]["router"])] == megatron


def test_f1_a_map_with_nothing_left_out_records_explicit_zeros():
    """Fail-before. The map was checked and nothing was left out: a vector of zeros, one per expert."""
    records = _run(MapRouter([0, 1, 1, 3], padded=[]), tensorquill.Router(EXPERTS, 1))
    assert [r.get(LEFT_OUT) for r in records] == [{"router": [0, 0, 0, 0]}] * 2
    assert not any(UNASSIGNED in r for r in records)  # a map, not ids: that check does not apply


def test_f1_a_map_with_no_paired_float_has_no_left_out_key():
    """Guard. With no float tensor of the map's shape, every true entry is counted (U1's rule) and no entry
    can be left out: the check does not apply, so no key, not zeros."""

    class Unpaired(MapRouter):
        def forward(self, h):
            return (self.probs * self.scale).sum(-1), self.routing.clone()  # [tokens]: not the map's shape

    records = _run(Unpaired([0, 1, 1, 3], padded=[(0, 2)]), tensorquill.Router(EXPERTS, 1))
    assert [r["moe"]["router"] for r in records] == [[1, 2, 1, 1]] * 2
    assert not any(LEFT_OUT in r or UNASSIGNED in r for r in records)


def test_a_record_without_the_new_keys_reads_back_without_them_and_zeros_stay_zeros():
    """Guard, on the sender's columns (`flight.py`): a record from before this change has no key and comes
    back from the Arrow row with no key, never a filled-in 0, so a reader sees "unknown". An explicit 0 and
    a zero vector come back as written. What the evidence makes of a missing key is lane W3's."""
    pytest.importorskip("pyarrow")
    from tensorquill.flight import record_to_row, row_to_record

    older = {"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": 3, "ts": 1.0, "grad_norm": None,
             "layers": {}, "moe": {"router": [1, 2, 0, 1]}}
    back = row_to_record(record_to_row(older))
    assert UNASSIGNED not in back and LEFT_OUT not in back
    newer = {**older, UNASSIGNED: {"router": 0}, LEFT_OUT: {"router": [0, 0, 0, 0]}}
    back = row_to_record(record_to_row(newer))
    assert back[UNASSIGNED] == {"router": 0} and back[LEFT_OUT] == {"router": [0, 0, 0, 0]}