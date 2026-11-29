"""The record's `layers`, `layers_not_read`, `moe_source` and `moe_stats`: what the capture writes
(lane AD3, contract part 7) and what the Python engine reads of them (lane AL-4′).
"""

from __future__ import annotations

import copy
import importlib.util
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
# `WAVE_AL_CONTRACT.md` section 1.5, as both engines read it:
#
# - An entry of `layers` that is not an object, and a `layers` value that is not an object, are
#   absent to every detector: read, not raised on (cases `layers_entry_not_object`,
#   `layers_value_not_object`).
# - Row S5, the owner's approved change of detector behaviour (Nov 24): a row whose only `layers`
#   entries are not objects holds no layer, as Rust reads it (case `layers_only_entries_not_object`).
#   That is the input count's side; the `layers_not_read` coverage's side is tested here on its own,
#   since no case record says `layers_not_read`.
# - A router's `diversity` that is not a finite number (a bool, a string, `null`, a non-finite
#   value, an entry that is not an object) is taken from the counts, as Rust's `Number` reads it, so
#   the per-step samples match `detect --samples` (case `moe_stats_diversity_refused`).
#
# The samples comparison needs the server binary (`TENSORQUILL_SERVER_BIN`, or one beside the
# interpreter) and pyarrow, and skips without them; everything else needs only the SDK.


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


def _binary():
    if importlib.util.find_spec("pyarrow") is None:
        return None
    from tensorquill.server_detect import find_binary

    return find_binary()


@pytest.mark.parametrize("name", ["moe_stats_diversity_refused", "moe_stats_real_fields", "moe_stats_float_in_int_field"])
def test_the_per_step_samples_match_detect_samples(name):
    """Case `moe_stats_diversity_refused` (section 1.5): `build_evidence`'s samples against the
    binary's `detect --samples`, through the SDK's Rust path. Two cases that already agree are
    pinned beside it."""
    binary = _binary()
    if binary is None:
        pytest.skip("tensorquill-server is not built (TENSORQUILL_SERVER_BIN), or pyarrow is not installed")
    records = CASES[name]["records"]
    python = evidence.build_evidence(copy.deepcopy(records), detectors="python")["samples"]
    rust = evidence.build_evidence(copy.deepcopy(records), detectors="rust", server_binary=binary)["samples"]
    assert len(python) == len(rust)
    for ours, theirs in zip(python, rust):
        assert {k: v for k, v in ours.items() if k != "diversity"} == {k: v for k, v in theirs.items() if k != "diversity"}
        assert ours["diversity"] == pytest.approx(theirs["diversity"], rel=1e-12, abs=0.0), ours["step"]


def test_the_refused_diversity_case_is_one_where_the_two_readings_differ():
    """The comparison above would pass for a wrong reason if `float(true)` gave the counts' value:
    it does not at the step the incident is reported."""
    records = CASES["moe_stats_diversity_refused"]["records"]
    router = "model.layers.0.block_sparse_moe.router"
    at = next(r for r in records if r["step"] == 14)
    assert at["moe_stats"][router]["diversity"] is True
    assert _from_counts(at["moe"][router]) != pytest.approx(1.0)


S5_INPUTS = {
    # Every entry not an object, no gradient at all: what S5 moves in the input counts (`numbers` too).
    "only_entries_not_objects_no_gradient": [
        {"schema_version": 1, "run_id": "s5", "rank": 0, "attempt": 1, "step": s, "ts": float(s), "layers": {"a": 5, "b": 5}}
        for s in range(12)],
    # The `layers_not_read` coverage's side.
    "only_entries_not_objects_layers_not_read": [
        {"schema_version": 1, "run_id": "s5", "rank": 0, "attempt": 1, "step": s, "ts": float(s), "layers": {"a": 5},
         "layers_not_read": {"model.layers.9": "a module the capture could not read"}} for s in range(12)],
    "a_layers_value_not_an_object_no_gradient": [
        {"schema_version": 1, "run_id": "s5", "rank": 0, "attempt": 1, "step": s, "ts": float(s), "layers": [1, 2]}
        for s in range(12)],
}


@pytest.mark.parametrize("name", list(S5_INPUTS))
def test_row_s5_reads_as_rust_reads_it(name):
    """Row S5 on both engines: the kinds' values, the incidents and the `layers` entry of
    `not_checked` are the same under `detectors="python"` and `"rust"`."""
    binary = _binary()
    if binary is None:
        pytest.skip("tensorquill-server is not built (TENSORQUILL_SERVER_BIN), or pyarrow is not installed")
    records = S5_INPUTS[name]
    python = evidence.build_evidence(copy.deepcopy(records), detectors="python")
    rust = evidence.build_evidence(copy.deepcopy(records), detectors="rust", server_binary=binary)
    kinds = ("non_finite", "activation_spike", "activation_drift", "dead_activations", "grad_spike")
    assert {k: python["kind_checks"].get(k) for k in kinds} == {k: rust["kind_checks"].get(k) for k in kinds}
    # No layer is read: not checked (`not_configured`, or `unavailable` where the capture said why).
    assert python["kind_checks"]["activation_spike"]["value"] in ("not_configured", "unavailable")
    assert python["incidents"] == rust["incidents"]

    def layers(built: dict) -> list:
        return [x for x in built.get("not_checked") or () if x.get("check") == "layers"]

    assert layers(python) == layers(rust)
