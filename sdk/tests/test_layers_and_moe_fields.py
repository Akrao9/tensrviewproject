"""The record's `layers`, `layers_not_read`, `moe_source` and `moe_stats`: what the capture writes
(lane AD3, contract part 7) and what the Python engine reads of them (lane AL-4′).
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import evidence


# ==== Lane AD3 (wave AD), item 7 ==================================================================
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


def _router_steps(model, n):
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(n):
        model(torch.randn(6, 20, 4)).backward()
        opt.step()
        opt.zero_grad()


# --- Item 7 (contract part 7): `layers_not_read` and `moe_source` on the record ---------------------



from tensorquill import flight  # noqa: E402


class _Out(nn.Module):
    """A block whose output is unreadable (`bad(step)` true: a sparse tensor) or a plain tensor."""

    def __init__(self, bad) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.bad = bad
        self.calls = 0

    def forward(self, x):
        y = self.lin(x)
        bad = self.bad(self.calls)
        self.calls += 1
        return y.to_sparse() if bad else y


class _Blocks(nn.Module):
    def __init__(self, bad0, bad1) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_Out(bad0), _Out(bad1)])

    def forward(self, x):
        total = 0
        for block in self.blocks:
            out = block(x)
            total = total + (out.to_dense() if out.layout != torch.strided else out).sum()
        return total


def _layer_records(bad0, bad1, steps=4, every=2):
    model = _Blocks(bad0, bad1)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=every, layers=["blocks.0", "blocks.1"])
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(steps):
        model(torch.randn(3, 4)).backward()
        opt.step()
        opt.zero_grad()
    session.close()
    return sink.records


NEVER, ALWAYS = (lambda step: False), (lambda step: True)


SPARSE = "its output is a sparse_coo tensor, not a dense one"


def test_layers_not_read_names_the_module_that_is_never_read_once_on_the_first_record():
    records = _layer_records(NEVER, ALWAYS)
    assert records[0]["layers_not_read"] == {"blocks.1": SPARSE}
    assert all("layers_not_read" not in r for r in records[1:])
    assert all(set(r["layers"]) == {"blocks.0"} for r in records)


def test_layers_not_read_names_every_module_when_none_is_read():
    records = _layer_records(ALWAYS, ALWAYS)
    assert records[0]["layers_not_read"] == {"blocks.0": SPARSE, "blocks.1": SPARSE}
    assert all(r["layers"] == {} for r in records)
    assert all("layers_not_read" not in r for r in records[1:])


def test_a_module_unread_on_some_steps_and_read_on_others_is_not_named():
    # Unreadable at the first step of the block and read on the others: a gap, not a limitation of
    # the capture. Its records lack it on that step only, as v1 states.
    # Beside it, a module never read, which is named.
    records = _layer_records(ALWAYS, lambda step: step == 0, steps=4, every=4)
    assert records[0]["layers_not_read"] == {"blocks.0": SPARSE}
    assert all("layers_not_read" not in r for r in records[1:])
    assert "blocks.1" not in records[0]["layers"] and all("blocks.1" in r["layers"] for r in records[1:])


def test_layers_not_read_travels_in_extra_json_as_moe_refused_does():
    records = _layer_records(NEVER, ALWAYS)
    row = flight.record_to_row(records[0])
    assert json.loads(row["extra_json"])["layers_not_read"] == {"blocks.1": SPARSE}
    assert flight.row_to_record(row)["layers_not_read"] == {"blocks.1": SPARSE}


# --- A watched block whose output holds no floating-point tensor -----------------------------------
# It was never read and nothing said so: no `layers_not_read`, and the activation kinds read
# `not_configured` where a block that cannot be read makes them `unavailable`. It is refused by name
# now, from the output's types alone, eager and compiled. An empty output is not refused: an expert
# given no tokens has no values on that forward, and is read when it has some.

NO_FLOAT = ("its output holds no real floating-point tensor at its top level (a tensor, or a tuple, list or dict "
            "of them)")

OUTPUTS = {
    "integer": (lambda y: (y > 0).long(), NO_FLOAT),
    "bool": (lambda y: y > 0, NO_FLOAT),
    "complex": (lambda y: torch.complex(y, y), NO_FLOAT),
    "none": (lambda y: None, NO_FLOAT),
    "integers-in-a-tuple": (lambda y: ((y > 0).long(), "text"), NO_FLOAT),
}


class _Odd(nn.Module):
    """A watched block whose output is `make(y)` while `odd(call)` (always when `odd` is None, with
    no counter, which a compiled module would guard on), else its plain output."""

    def __init__(self, make, odd) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.make, self.odd, self.calls = make, odd, 0

    def forward(self, x):
        y = self.lin(x)
        if self.odd is None:
            return self.make(y)
        odd = self.odd(self.calls)
        self.calls += 1
        return self.make(y) if odd else y


class _OddModel(nn.Module):
    def __init__(self, make, odd) -> None:
        super().__init__()
        self.q = _Odd(make, odd)
        self.out = nn.Linear(4, 1)

    def forward(self, x):
        self.q(x)
        return self.out(x).sum()


def _odd_records(make, odd=None, steps=4, every=2, backend=None):
    torch._dynamo.reset()
    model = _OddModel(make, odd)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=every, layers=["q"])
    forward = model if backend is None else torch.compile(model, backend=backend, fullgraph=True)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    try:
        with torch._dynamo.config.patch(error_on_recompile=True):
            for _ in range(steps):
                forward(torch.randn(3, 4)).backward()
                opt.step()
                opt.zero_grad()
        session.close()
    finally:
        torch._dynamo.reset()
    return sink.records


@pytest.mark.parametrize(("output", "backend"), [
    pytest.param(output, backend, id=f"{output}-{'compiled' if backend else 'eager'}")
    for output in OUTPUTS for backend in (None, "eager")
    if not (backend and output == "integers-in-a-tuple")  # a string in a compiled output is another subject
])
def test_a_block_whose_output_holds_no_floating_point_tensor_is_named(output, backend):
    make, why = OUTPUTS[output]
    records = _odd_records(make, backend=backend)  # compiled: fullgraph, and a recompile raises
    assert records[0]["layers_not_read"] == {"q": why}
    assert all("layers_not_read" not in r for r in records[1:])
    assert all(r["layers"] == {} for r in records)
    checks = evidence.build_evidence(records)["kind_checks"]
    assert {checks[kind]["value"] for kind in ("activation_spike", "dead_activations")} == {"unavailable"}


@pytest.mark.parametrize("make", [OUTPUTS["integer"][0], lambda y: y[:0]], ids=["integer", "empty"])
def test_a_block_read_on_a_step_of_its_block_is_not_named(make):
    # Integer (or empty) on the first step, read on the second of the same block: not named.
    records = _odd_records(make, odd=lambda step: step == 0, steps=4, every=2)
    assert all("layers_not_read" not in r for r in records)
    assert "q" not in records[0]["layers"] and all("q" in r["layers"] for r in records[1:])


class _Expert(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 4)

    def forward(self, tokens):
        return self.lin(tokens)


class _Routed(nn.Module):
    """A watched expert called on the tokens routed to it, none on the first steps."""

    def __init__(self) -> None:
        super().__init__()
        self.expert = _Expert()
        self.out = nn.Linear(4, 1)

    def forward(self, x, tokens):
        return self.out(x).sum() + self.expert(tokens).sum()


def _expert_run(hooked, backend, empty_steps=8, steps=16):
    """Records (or None when not hooked) and how many graphs Dynamo compiled. Compiled: fullgraph,
    with recompiles raising inside each phase; the one recompile between the phases is the model's own
    (its expert's input goes from 0 rows to 3), made the same without TensorQuill."""
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    torch.manual_seed(0)
    model = _Routed()
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=4, layers=["expert"]) if hooked else None
    forward = model if backend is None else torch.compile(model, backend=backend, fullgraph=True)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    def step(i):
        x = torch.randn(3, 4)
        forward(x, x[:0] if i < empty_steps else x).backward()
        opt.step()
        opt.zero_grad()

    try:
        with torch._dynamo.config.patch(error_on_recompile=True):
            for i in range(empty_steps):
                step(i)
        step(empty_steps)
        with torch._dynamo.config.patch(error_on_recompile=True):
            for i in range(empty_steps + 1, steps):
                step(i)
        if session is not None:
            session.close()
        graphs = counters["stats"]["unique_graphs"]
    finally:
        torch._dynamo.reset()
    return (sink.records if hooked else None), graphs


@pytest.mark.parametrize("backend", [None, "eager"], ids=["eager", "compiled"])
def test_an_expert_with_no_tokens_on_its_first_steps_and_read_after_is_never_named(backend):
    """An empty output is no values on that forward, not a block that cannot be read: an expert given
    no tokens for its first 8 steps (two whole blocks of steps) and read after is not named, and the
    run reads healthy, as it did before the refusals of non-float outputs. Compiled, TensorQuill adds no
    graph and no recompile."""
    records, graphs = _expert_run(True, backend)
    assert all("layers_not_read" not in r for r in records)
    assert [("expert" in r["layers"]) for r in records] == [False] * 8 + [True] * 8
    assert evidence.build_evidence(records)["run_state"]["state"] == "healthy"
    if backend is not None:
        assert graphs == _expert_run(False, backend)[1]


def test_a_block_refused_for_a_whole_block_of_steps_stays_named_when_read_later():
    """The stated limit: the note is written with the steps, so a block whose output held no float
    tensor on every step of its first block and is read later stays named (and the run degraded)."""
    records = _odd_records(OUTPUTS["integer"][0], odd=lambda step: step < 2, steps=6, every=2)
    assert records[0]["layers_not_read"] == {"q": NO_FLOAT}
    assert all("layers_not_read" not in r for r in records[1:])
    assert [("q" in r["layers"]) for r in records] == [False, False, True, True, True, True]


class _Sub(torch.Tensor):
    """A plain tensor subclass, which the hooks refuse under `torch.compile`."""


def test_a_refused_tensor_subclass_under_compile_does_not_recompile():
    """The traced hook stores its reason and never reads it, so its first refusal no longer recompiles
    the graph (it read the reasons' list, which guarded the graph on its length)."""
    make = lambda y: y.detach().as_subclass(_Sub)  # noqa: E731
    try:  # the same model compiled without TensorQuill: PyTorch 2.6 cannot trace this subclass
        torch._dynamo.reset()
        torch.compile(_OddModel(make, None), backend="eager", fullgraph=True)(torch.randn(3, 4))
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"this PyTorch cannot compile the model without TensorQuill: {type(error).__name__}")
    finally:
        torch._dynamo.reset()
    records = _odd_records(make, backend="eager")
    assert records[0]["layers_not_read"] == {
        "q": "its output is a _Sub, a tensor subclass, which TensorQuill does not read under torch.compile"}


SOURCES = {
    "logits": {"form": "scores", "point": "requested"},
    "integer ids": {"form": "indices", "point": "unknown"},
    "indices=": {"form": "indices", "point": "unknown"},
    "routing map": {"form": "map", "point": "unknown"},
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backend", [None, "aot_eager"], ids=["eager", "compiled"])
@pytest.mark.parametrize("path", list(PATHS))
def test_moe_source_says_the_form_and_the_point_once_on_the_first_record(path, backend, device):
    records, _, _, _ = _count(path, device, backend)
    assert records[0]["moe_source"] == {"router": SOURCES[path]}
    assert all("moe_source" not in r for r in records[1:])
    # Counts are as before: the two slots added for the form are not in `moe`.
    assert all(len(r["moe"]["router"]) == E for r in records)


def test_moe_source_never_says_dispatched_and_travels_in_extra_json():
    for path in PATHS:
        records, _, _, _ = _count(path, "cpu", None)
        assert records[0]["moe_source"]["router"]["point"] != "dispatched"
        row = flight.record_to_row(records[0])
        assert flight.row_to_record(row)["moe_source"] == {"router": SOURCES[path]}


def test_a_refused_router_has_no_moe_source_and_the_counted_one_beside_it_has():
    torch.manual_seed(0)
    model = _Net(lambda logits: logits)
    model.other = _Gate(lambda logits: logits[..., :3])  # logits of another width: refused
    forward = model.forward
    model.forward = lambda x: (model.other(model.embed(x)), forward(x))[1]
    sink = tensorquill.MemorySink()
    with pytest.warns(RuntimeWarning, match="not counting the router 'other'"):
        session = tensorquill.init(model, sink=sink, every=2, capture="routers",
                                   routers={"router": Router(E, K), "other": Router(E, K)})
        _router_steps(model, 2)
        session.close()
    assert "other" in sink.records[0]["moe_refused"]
    assert sink.records[0]["moe_source"] == {"router": SOURCES["logits"]}


def test_moe_source_waits_for_the_first_step_that_counted_the_router():
    torch.manual_seed(0)
    model = _Net(lambda logits: logits)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1, capture="routers", routers={"router": Router(E, K)})
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for step in range(3):
        if step == 0:
            model.head(model.embed(torch.randn(6, 20, 4))).pow(2).mean().backward()  # the router not called
        else:
            model(torch.randn(6, 20, 4)).backward()
        opt.step()
        opt.zero_grad()
    session.close()
    assert [("moe_source" in r) for r in sink.records] == [False, True, False]
    assert sink.records[1]["moe_source"] == {"router": SOURCES["logits"]}


# ==== Lane AL-4′ (wave AL, step 2) ================================================================
# Lane AL-4′ (wave AL, step 2): what the Python engine reads of `layers` and `moe_stats`.
#
# `WAVE_AL_CONTRACT.md` section 1.5:
#
# - An entry of `layers` that is not an object, and a `layers` value that is not an object, are
#   absent to every detector: read, not raised on (cases `layers_entry_not_object`,
#   `layers_value_not_object`).
# - Row S5, the owner's approved change of detector behaviour (Nov 24): a row whose only `layers`
#   entries are not objects holds no layer (case `layers_only_entries_not_object`).
#   That is the input count's side; the `layers_not_read` coverage's side is tested here on its own,
#   since no case record says `layers_not_read`.
# - A router's `diversity` that is not a finite number (a bool, a string, `null`, a non-finite
#   value, an entry that is not an object) is taken from the counts, in every per-step sample
#   (case `moe_stats_diversity_refused`).
#
# Everything here needs only the SDK.


HERE = Path(__file__).parent


DOCUMENT = json.loads((HERE / "fixtures" / "wave_al" / "cases.json").read_text())


CASES = {c["name"]: c for c in DOCUMENT["cases"]}


LAYER_CASES = ["layers_entry_not_object", "layers_value_not_object", "layers_only_entries_not_object"]


def _brief(incident: dict) -> dict:
    out = {"kind": incident["kind"], "step": incident.get("step")}
    for key in ("layers", "modules", "gradients", "routers", "router", "parameters", "experts"):
        if key in incident:
            value = incident[key]
            out[key] = sorted(value) if isinstance(value, dict) else value
    return out


@pytest.mark.parametrize("name", LAYER_CASES)
def test_the_python_engine_reports_what_the_case_expects(name):
    case = CASES[name]
    want = case["expect"]["python"]
    built = evidence.build_evidence(copy.deepcopy(case["records"]), detectors="python")
    assert [_brief(i) for i in built["incidents"]] == want["incidents"]
    assert {k: (built["kind_checks"].get(k) or {}).get("value") for k in want["kind_checks"]} == want["kind_checks"]
    assert built["run_state"]["state"] == want["run_state"]


@pytest.mark.parametrize("name", ["layers_entry_not_object", "layers_value_not_object"])
def test_a_layers_entry_or_value_that_is_not_an_object_reads_as_the_clean_records(name):
    """Section 1.5: absent, so the evidence is the clean records' (`clean_records`), whole."""
    case = CASES[name]
    built = evidence.build_evidence(copy.deepcopy(case["records"]), detectors="python")
    clean = evidence.build_evidence(copy.deepcopy(case["clean_records"]), detectors="python")
    assert built["incidents"] == clean["incidents"]
    assert built["kind_checks"] == clean["kind_checks"]


def test_a_row_whose_only_entries_are_not_objects_counts_no_layer():
    """Row S5, the input counts (`evidence.py` near line 3354): `layers` and `numbers` count only a
    row that holds an entry that is an object."""
    rows = [{"step": 0, "layers": {"a": 5, "b": [1]}},
            {"step": 1, "layers": {"a": 5, "b": {"mean": 0.0, "std": 1.0, "abs_max": 3.0, "zero_frac": 0.0}}},
            {"step": 2, "layers": [1, 2]},
            {"step": 3, "layers": {}}]
    counts = evidence.input_counts(rows)
    assert (counts["steps"], counts["layers"], counts["numbers"]) == (4, 1, 1)


def test_a_row_whose_only_entries_are_not_objects_is_no_layer_read_for_the_coverage():
    """Row S5, the `layers_not_read` coverage (`evidence.py` near line 1013): a capture that read no
    layer as an object has coverage "none", and the activation kinds are listed."""
    said = {"model.layers.9": "a module the capture could not read"}
    only = [{"step": s, "layers": {"model.layers.0": 5}, "layers_not_read": said} for s in range(3)]
    found = evidence.layers_not_read_not_checked(only)
    assert found["coverage"] == "none" and found["kinds"] == list(evidence.LAYERS_NOT_READ_KINDS)
    some = [*only, {"step": 3, "layers": {"model.layers.0": {"mean": 0.0, "std": 1.0, "abs_max": 3.0, "zero_frac": 0.0}}}]
    found = evidence.layers_not_read_not_checked(some)
    assert found["coverage"] == "partial" and "kinds" not in found


def test_non_finite_reads_the_object_entries_beside_one_that_is_not():
    records = copy.deepcopy(CASES["layers_entry_not_object"]["records"])
    records[4]["layers"]["model.layers.3"]["abs_max"] = "nan"
    built = evidence.build_evidence(records, detectors="python")
    [hit] = [i for i in built["incidents"] if i["kind"] == "non_finite"]
    assert (hit["step"], hit["layers"]) == (4, ["model.layers.3"])


def _router_records(diversity_of: dict[int, object], moe_stats_of: dict[int, object] | None = None) -> list[dict]:
    """A top-1 router of four experts over six steps, uneven from step 3, its `diversity` set per step."""
    router = "model.layers.0.block_sparse_moe.router"
    out = []
    for step in range(6):
        counts = [10, 10, 10, 10] if step < 3 else [25, 5, 5, 5]
        stats = {"routed_tokens": 40, "entropy": 1.0, "dead_experts": 0, "dead_frac": 0.0}
        if step in diversity_of:
            stats["diversity"] = diversity_of[step]
        moe_stats = (moe_stats_of or {}).get(step, {router: stats})
        out.append({"schema_version": 1, "run_id": "div", "rank": 0, "attempt": 1, "step": step, "ts": float(step),
                    "moe": {router: counts}, "moe_top_k": {router: 1}, "moe_stats": moe_stats, "grad_norm": 1.0})
    return out


def _from_counts(counts: list[int]) -> float:
    shares = [c / sum(counts) for c in counts if c > 0]
    return math.exp(-math.fsum(s * math.log(s) for s in shares)) / len(counts)


@pytest.mark.parametrize("value", [True, False, "nan", "inf", "0.5", None, float("nan"), float("inf"), [0.5], {"v": 0.5}])
def test_a_diversity_that_is_not_a_finite_number_is_taken_from_the_counts(value):
    records = _router_records({3: value, 4: 0.25})
    samples = evidence.build_evidence(records, detectors="python")["samples"]
    by_step = {s["step"]: s["diversity"] for s in samples}
    assert by_step[3] == pytest.approx(_from_counts([25, 5, 5, 5]))
    assert by_step[4] == 0.25  # a finite number recorded is taken as it is
    assert by_step[5] == pytest.approx(_from_counts([25, 5, 5, 5]))  # none recorded


def test_a_moe_stats_entry_or_value_that_is_not_an_object_is_taken_from_the_counts():
    router = "model.layers.0.block_sparse_moe.router"
    records = _router_records({}, {3: {router: 5}, 4: [1, 2], 5: "text"})
    samples = evidence.build_evidence(records, detectors="python")["samples"]
    assert [s["diversity"] for s in samples if s["step"] >= 3] == pytest.approx([_from_counts([25, 5, 5, 5])] * 3)


def _recorded_diversity(record: dict, router: str):
    """The record's `diversity` for `router` when it is a finite number (not a bool), else None."""
    stats = record.get("moe_stats")
    entry = stats.get(router) if isinstance(stats, dict) else None
    value = entry.get("diversity") if isinstance(entry, dict) else None
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return value
    return None


@pytest.mark.parametrize("name", ["moe_stats_diversity_refused", "moe_stats_real_fields", "moe_stats_float_in_int_field"])
def test_each_case_s_samples_take_a_diversity_that_is_not_a_finite_number_from_the_counts(name):
    """Case `moe_stats_diversity_refused` (section 1.5), and two cases whose records hold numbers there: each
    per-step sample's `diversity` is the record's where that is a finite number, and the counts' otherwise."""
    records = CASES[name]["records"]
    samples = evidence.build_evidence(copy.deepcopy(records), detectors="python")["samples"]
    by_step = {r["step"]: r for r in records}
    assert samples
    for sample in samples:
        record = by_step[sample["step"]]
        recorded = _recorded_diversity(record, sample["router"])
        want = _from_counts(record["moe"][sample["router"]]) if recorded is None else recorded
        assert sample["diversity"] == pytest.approx(want, rel=1e-12, abs=0.0), sample["step"]


def test_the_refused_diversity_case_is_one_where_the_two_readings_differ():
    """The test above would pass for a wrong reason if `float(true)` gave the counts' value:
    it does not at the step the incident is reported."""
    records = CASES["moe_stats_diversity_refused"]["records"]
    router = "model.layers.0.block_sparse_moe.router"
    at = next(r for r in records if r["step"] == 14)
    assert at["moe_stats"][router]["diversity"] is True
    assert _from_counts(at["moe"][router]) != pytest.approx(1.0)
