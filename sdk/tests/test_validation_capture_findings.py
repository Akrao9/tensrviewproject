"""Findings of the Dec 12, 2026 validation runs (`examples/seeded_kinds.py --case validation`): a check that could not
look, read as judged, and a capture limit.

Fixed on Dec 12, 2026 in the readers, from what the records hold (nothing changed on the training thread), and held
here as regression tests:

- A module named in `layers=` that is never called was named nowhere. The capture now writes the watched names once,
  on its first record (`layers_named`), and the `layers` entry of `not_checked` names a watched module no record
  carried (`evidence_activations.NEVER_READ`).
- A loader that records no `batch_hash` (a `batch_sampler` that is a plain list) left `data_stalled` reading
  `checked` though its `same_batch` half could not look. `DataStalled.not_checked_entry` now lists a `data_hash`
  entry with coverage `partial`; the kind stays `checked` for its `no_batch` half.
- Narrowed on Dec 12, 2026 (join): the `data_hash` entry, which degrades the run, is raised only where the loader
  was watched (records that carry `epoch`: `session.watch_loader` and the Hugging Face callback) and `same_batch`
  could not look. A plain loop that notes batches with `session.data(batch=...)` and no indices, to count labels or
  reply endings, never asked for batch identity: its run is not degraded, and `data_stalled`'s own entry still
  says `reasons_not_judged: ["same_batch"]`, which the CLI summary prints.

Still limits, held as strict expected failures (a fix is in the per-step path and needs a timing run):

- A float32 gradient whose norm is finite but whose sum of squares overflows float32 (4096 values of 1e18: norm
  6.4e19, squares 4.1e39) is recorded as `inf` by the per-parameter norm (`_foreach_norm` in float32), and
  `non_finite` names it, though no value is infinite. BUG-04 fixed the same overflow in the total (`_add_square`),
  not in each parameter's own norm.
- On CUDA only, a layer output whose finite values spread past float32's squares (N * s**2 above 3.4e38: 4096 values
  of +-1e18) has its std recorded as `inf`, because CUDA's `torch.std_mean` accumulates in float32; the CPU reads
  it finite. Measured on an RTX PRO 6000 Blackwell (PyTorch 2.15.0+cu132, Dec 12, 2026): the largest finite spread
  is sqrt(3.4e38 / N), 2.9e17 at N = 4096, 1.8e16 at 2**20 and 4.7e15 at 15,728,640.
"""

from __future__ import annotations

import math

import pytest
import torch

import tensorquill

OVERFLOW = "a finite gradient norm whose squares overflow float32 is recorded as inf (validation finding, Dec 12, 2026)"


def capture(tmp_path, model, steps, **options):
    path = tmp_path / "run.jsonl"
    session = tensorquill.init(model, run_id="finding", sink=tensorquill.JsonlSink(path), every=1,
                               heartbeat_seconds=None, stack_seconds=None, **options)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    with session:
        for _ in range(steps):
            optimizer.zero_grad()
            model(torch.randn(2, 64)).sum().backward()
            optimizer.step()
    records = tensorquill.load_records(path)
    return records, tensorquill.build_evidence(records)


@pytest.mark.xfail(strict=True, reason=OVERFLOW)
def test_a_gradient_norm_beyond_float32_squares_is_recorded_finite(tmp_path):
    model = torch.nn.Linear(64, 64)
    model.weight.register_hook(lambda grad: torch.full_like(grad, 1e18))
    records, evidence = capture(tmp_path, model, 2, capture="full")
    norm = float(records[-1]["grad_norms"]["weight"])
    assert math.isfinite(norm) and abs(norm / (1e18 * 64) - 1) < 1e-3
    assert not [i for i in evidence["incidents"] if i["kind"] == "non_finite"]


STD_OVERFLOW = ("on CUDA torch.std_mean accumulates in float32, so the std of 4096 finite values of +-1e18 is recorded as "
                "inf (validation finding, Dec 12, 2026; RTX PRO 6000 Blackwell, PyTorch 2.15.0+cu132)")


class Wide(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 1.0


class WithWide(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(64, 1)
        self.wide = Wide()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.wide(torch.tensor([1e18, -1e18], device=x.device).repeat(2048))
        return self.lin(x)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS device")),
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")),
])
def test_a_layer_whose_finite_output_spreads_past_float32_squares_raises_no_non_finite(tmp_path, device):
    """A layer output of 4096 finite values of +-1e18 (N * s**2 = 4.1e39, past float32's 3.4e38). On the CPU the std
    is read finite, 1e18. On CUDA and Apple MPS (`torch.std_mean` sums in float32 there; STD_OVERFLOW) it is
    recorded as inf, and since its abs_max is finite it is named under `not_checked` as `layer_overflow` with that peak, not raised as
    `non_finite` (FIX-overflow, Dec 13, 2026)."""
    model = WithWide().to(device)
    path = tmp_path / "run.jsonl"
    session = tensorquill.init(model, run_id="wide", sink=tensorquill.JsonlSink(path), every=1, capture="full",
                               layers=["wide"], heartbeat_seconds=None, stack_seconds=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    with session:
        for _ in range(2):
            optimizer.zero_grad()
            model(torch.randn(2, 64, device=device)).sum().backward()
            optimizer.step()
    records = tensorquill.load_records(path)
    stats = records[-1]["layers"]["wide"]
    assert stats["abs_max"] == pytest.approx(1e18, rel=1e-6)
    evidence = tensorquill.build_evidence(records)
    assert not [i for i in evidence["incidents"] if i["kind"] == "non_finite"]
    entry = next((n for n in evidence.get("not_checked", []) if n.get("check") == "layer_overflow"), None)
    std = float(stats["std"])
    if math.isfinite(std):
        assert abs(std / 1e18 - 1) < 1e-3 and entry is None, stats
    else:
        assert device in ("cuda", "mps") and entry["modules"] == ["wide"], (stats, entry)
        assert entry["overflowed"]["wide"]["abs_max"] == pytest.approx(1e18, rel=1e-6)


class TwoBranches(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.used = torch.nn.Linear(64, 64)
        self.unused = torch.nn.Linear(64, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.used(x)


def test_a_captured_module_never_called_is_named_as_not_judged(tmp_path):
    records, evidence = capture(tmp_path, TwoBranches(), 3, capture="full", layers=["used", "unused"])
    assert records[0]["layers_named"] == ["used", "unused"]
    assert not any("layers_named" in r for r in records[1:])
    entry = next((n for n in evidence.get("not_checked", []) if n.get("check") == "layers"), {})
    assert entry.get("modules") == ["unused"] and entry.get("coverage") == "partial" and "kinds" not in entry
    assert entry["step"] == records[0]["step"] and "not called on any step" in entry["reason"]
    assert "unused" in evidence["kind_checks"]["dead_activations"].get("modules_not_judged", [])
    assert evidence["kind_checks"]["dead_activations"]["value"] == "checked"


def test_a_module_the_capture_chose_itself_and_never_called_is_not_listed(tmp_path):
    records, evidence = capture(tmp_path, TwoBranches(), 3, capture="full", layers="all")
    assert not any("layers_named" in r for r in records)
    assert not [n for n in evidence.get("not_checked", []) if n.get("check") == "layers"]
    assert evidence["run_state"]["state"] == "healthy"


def test_modules_named_in_any_collection_are_written_once_in_the_capture_s_order(tmp_path):
    records, _ = capture(tmp_path, TwoBranches(), 2, capture="full", layers=("unused", "used"))
    assert records[0]["layers_named"] == ["unused", "used"]
    records, _ = capture(tmp_path, TwoBranches(), 2, capture="full", layers=iter(["used", "unused"]))
    assert records[0]["layers_named"] == ["used", "unused"]


def test_a_module_called_on_a_later_step_is_not_named(tmp_path):
    model = TwoBranches()
    calls = {"n": 0}

    def forward(x):
        calls["n"] += 1
        return model.used(x) + (model.unused(x) if calls["n"] == 3 else 0)
    model.forward = forward
    _, evidence = capture(tmp_path, model, 3, capture="full", layers=["used", "unused"])
    assert not [n for n in evidence.get("not_checked", []) if n.get("check") == "layers"]


def test_a_loader_whose_batches_cannot_be_hashed_does_not_read_as_checked(tmp_path):
    model = torch.nn.Linear(64, 1)
    rows = torch.utils.data.TensorDataset(torch.randn(8, 64))
    loader = torch.utils.data.DataLoader(rows, batch_sampler=[[0, 1]] * 8)
    path = tmp_path / "run.jsonl"
    session = tensorquill.init(model, run_id="unhashed", sink=tensorquill.JsonlSink(path), every=1,
                               heartbeat_seconds=None, stack_seconds=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    with session:
        for (batch,) in session.watch_loader(loader):
            optimizer.zero_grad()
            model(batch).sum().backward()
            optimizer.step()
    records = tensorquill.load_records(path)
    assert [r["data"].get("batches") for r in records] == [1] * 8
    evidence = tensorquill.build_evidence(records)
    assert not [i for i in evidence["incidents"] if i["kind"] == "data_stalled"]
    entry = next(n for n in evidence["not_checked"] if n.get("check") == "data_hash")
    assert entry["coverage"] == "partial" and entry["step"] == records[0]["step"] and "kinds" not in entry
    assert "same_batch" in entry["reason"] and "pass ids= to session.watch_loader" in entry["reason"]
    assert evidence["kind_checks"]["data_stalled"]["value"] == "checked"
    assert evidence["kind_checks"]["data_stalled"]["reasons_not_judged"] == ["same_batch"]
    assert evidence["run_state"]["state"] == "degraded"


def _watched_run(tmp_path, name, loop):
    model = torch.nn.Linear(64, 1)
    path = tmp_path / f"{name}.jsonl"
    session = tensorquill.init(model, run_id=name, sink=tensorquill.JsonlSink(path), every=1,
                               heartbeat_seconds=None, stack_seconds=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    with session:
        for batch in loop(session):
            optimizer.zero_grad()
            model(batch).sum().backward()
            optimizer.step()
    return tensorquill.load_records(path)


class _Stream(torch.utils.data.IterableDataset):
    def __iter__(self):
        for _ in range(8):
            yield torch.randn(64)


def test_an_iterable_dataset_watched_without_ids_gets_the_data_hash_entry(tmp_path):
    records = _watched_run(tmp_path, "stream", lambda s: s.watch_loader(torch.utils.data.DataLoader(_Stream(), batch_size=2)))
    assert all(r["data"]["batches"] == 1 and "batch_hash" not in r["data"] for r in records)
    evidence = tensorquill.build_evidence(records)
    assert [n["check"] for n in evidence["not_checked"]] == ["data_hash"]
    assert evidence["kind_checks"]["data_stalled"]["reasons_not_judged"] == ["same_batch"]
    assert evidence["run_state"]["state"] == "degraded"


def test_a_plain_loop_noting_batches_without_indices_is_not_degraded_and_says_same_batch_was_not_looked_for(tmp_path):
    def loop(session):
        for _ in range(6):
            batch = torch.randn(2, 64)
            session.data(batch={"input_ids": torch.ones(2, 8, dtype=torch.long), "labels": torch.ones(2, 8, dtype=torch.long)})
            yield batch
    records = _watched_run(tmp_path, "plain", loop)
    assert all(r["data"]["batches"] == 1 and "batch_hash" not in r["data"] and "epoch" not in r["data"] for r in records)
    evidence = tensorquill.build_evidence(records)
    assert not [n for n in evidence.get("not_checked", []) if n.get("check") == "data_hash"]
    assert evidence["run_state"]["state"] == "healthy"
    check = evidence["kind_checks"]["data_stalled"]
    assert check["value"] == "checked" and check["reasons_not_judged"] == ["same_batch"]
    summary = tensorquill.incident_summary(evidence)
    assert "data_stalled checked in part: same_batch not looked for" in summary
    from tensorquill.mcp_render import KIND_CHECK_KEYS
    assert "reasons_not_judged" in KIND_CHECK_KEYS


def test_a_plain_loop_noting_indices_gets_neither_the_entry_nor_the_reason(tmp_path):
    def loop(session):
        for index in range(6):
            session.data([index])
            yield torch.randn(2, 64)
    records = _watched_run(tmp_path, "indexed", loop)
    assert all(r["data"].get("batch_hash") for r in records)
    evidence = tensorquill.build_evidence(records)
    assert not [n for n in evidence.get("not_checked", []) if n.get("check") == "data_hash"]
    assert "reasons_not_judged" not in evidence["kind_checks"]["data_stalled"]
    assert evidence["run_state"]["state"] == "healthy"
    assert "checked in part" not in tensorquill.incident_summary(evidence)


def test_a_hashed_loader_and_a_loader_that_drew_nothing_get_no_data_hash_entry(tmp_path):
    model = torch.nn.Linear(64, 1)
    rows = torch.utils.data.TensorDataset(torch.randn(8, 64))
    loader = torch.utils.data.DataLoader(rows, batch_size=2)
    path = tmp_path / "run.jsonl"
    session = tensorquill.init(model, run_id="hashed", sink=tensorquill.JsonlSink(path), every=1,
                               heartbeat_seconds=None, stack_seconds=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    with session:
        for (batch,) in session.watch_loader(loader):
            optimizer.zero_grad()
            model(batch).sum().backward()
            optimizer.step()
    records = tensorquill.load_records(path)
    assert all(r["data"].get("batch_hash") for r in records)
    assert not [n for n in tensorquill.build_evidence(records).get("not_checked", []) if n.get("check") == "data_hash"]
    assert "reasons_not_judged" not in tensorquill.build_evidence(records)["kind_checks"]["data_stalled"]
    nothing = [{"step": s, "data": {"batches": 0}} for s in range(4)]
    assert not [n for n in tensorquill.build_evidence(nothing).get("not_checked", []) if n.get("check") == "data_hash"]


def _starve_records(low_only: bool) -> list[dict]:
    """Top-1 routers of 4 experts over 70 steps: `low` routes 4 tokens a step (50 expected an expert in a window of
    50, under STARVE_MIN_EXPECTED), `high` 400 (judged on every full window)."""
    routers = {"low": [1, 1, 1, 1]} if low_only else {"low": [1, 1, 1, 1], "high": [100, 100, 100, 100]}
    return [{"schema_version": 1, "run_id": "starve", "rank": 0, "attempt": 1, "step": step, "ts": float(step),
             "grad_norm": 1.0, "moe": dict(routers), "moe_top_k": {name: 1 for name in routers}} for step in range(70)]


def test_a_starvation_window_under_the_traffic_floor_names_its_router_by_the_existing_states():
    alone = tensorquill.build_evidence(_starve_records(True))
    entry = next(n for n in alone["not_checked"] if n["check"] == "starve_traffic")
    assert entry["routers"] == ["low"] and entry["coverage"] == "none" and entry["step"] == 49
    assert alone["kind_checks"]["starved_experts"]["value"] == "unavailable"
    assert alone["kind_checks"]["moe_imbalance"]["value"] == "unavailable"
    assert alone["kind_checks"]["moe_imbalance"]["check"] == "imbalance_traffic"
    beside = tensorquill.build_evidence(_starve_records(False))
    entry = next(n for n in beside["not_checked"] if n["check"] == "starve_traffic")
    assert entry["routers"] == ["low"] and entry["coverage"] == "partial" and "kinds" not in entry
    assert beside["kind_checks"]["starved_experts"]["value"] == "checked"
    assert beside["kind_checks"]["starved_experts"]["routers_not_judged"] == ["low"]
    assert beside["kind_checks"]["moe_imbalance"]["routers_not_judged"] == ["low"]
    short = tensorquill.build_evidence(_starve_records(True)[:49])
    assert not [n for n in short.get("not_checked", []) if n["check"] == "starve_traffic"]


def _finding_records(tmp_path) -> dict[str, list[dict]]:
    (tmp_path / "never").mkdir()
    never, _ = capture(tmp_path / "never", TwoBranches(), 4, capture="full", layers=["used", "unused"])
    model = torch.nn.Linear(64, 1)
    rows = torch.utils.data.TensorDataset(torch.randn(8, 64))
    loader = torch.utils.data.DataLoader(rows, batch_sampler=[[0, 1]] * 8)
    path = tmp_path / "unhashed.jsonl"
    session = tensorquill.init(model, run_id="unhashed", sink=tensorquill.JsonlSink(path), every=3,
                               heartbeat_seconds=None, stack_seconds=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    with session:
        for (batch,) in session.watch_loader(loader):
            optimizer.zero_grad()
            model(batch).sum().backward()
            optimizer.step()
    return {"never called": never, "unhashed": tensorquill.load_records(path),
            "starve alone": _starve_records(True), "starve beside": _starve_records(False)}


def test_the_three_entries_hold_the_prefix_rule_and_read_back_from_a_judge_report(tmp_path):
    """The `layers` entry from `layers_named`, `data_hash` and `starve_traffic` are running state: fed in pieces
    (one record at a time cuts between the record that carries `layers_named` and the rest), and by `feed_all`, a
    judge's evidence is `build_evidence`'s on the records so far, and evidence read back from its report equals it."""
    from test_judge_report import _j5
    from test_rank_judge import _feed_all, _hold_the_prefix_rule, _one_feed

    for name, records in _finding_records(tmp_path).items():
        built = tensorquill.build_evidence([dict(r) for r in records])
        assert {n["check"] for n in built["not_checked"]} & {"layers", "data_hash", "starve_traffic"}, name
        assert _hold_the_prefix_rule(name, records) > 0
        want = _one_feed(records)
        for size in (1, 2, 5):
            assert _feed_all(records, size)[0] == want, (name, size)
        assert _j5(tmp_path / "report" / name.replace(" ", "-"), records) == [], name


def test_the_run_and_the_mcp_answer_carry_what_a_rank_did_not_judge(tmp_path):
    """The all-ranks view's `kind_checks` gives the union of the ranks' `routers_not_judged` and `reasons_not_judged`
    with each rank's list where they differ, and an MCP answer passes both keys on (`KIND_CHECK_KEYS`)."""
    import json

    from tensorquill import evidence as ev
    from tensorquill.mcp_protocol import handle_line
    from tensorquill.mcp_source import Source

    checks = {rank: {kind: {"value": "checked", "enough_history": True} for kind in ev.SERVER_KINDS} for rank in (0, 1)}
    checks[0]["starved_experts"]["routers_not_judged"] = ["low"]
    checks[1]["data_stalled"]["reasons_not_judged"] = ["same_batch"]
    others = ev.other_kind_checks(status=None, status_expected=False, not_checked=[], flight_recorder=False,
                                  traincheck=False)
    run = ev.run_kind_checks(checks, others, memory={}, status=None)
    assert run["starved_experts"]["routers_not_judged"] == ["low"]
    assert run["starved_experts"]["routers_not_judged_by_rank"] == {"0": ["low"]}
    assert run["data_stalled"]["reasons_not_judged"] == ["same_batch"]
    path = tmp_path / "starve.rank0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in _starve_records(False)), encoding="utf-8")
    line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": "list_incidents", "arguments": {}}}).encode()
    answer = json.loads(json.loads(handle_line(Source(path), line))["result"]["content"][0]["text"])
    assert answer["kind_checks"]["starved_experts"]["routers_not_judged"] == ["low"]
    assert any(n["check"] == "starve_traffic" for n in answer["not_checked"])


def test_compare_does_not_list_the_named_modules_as_a_series_not_compared(tmp_path):
    from tensorquill.divergence import first_divergence

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    named, _ = capture(tmp_path / "a", TwoBranches(), 3, capture="full", layers=["used", "unused"])
    blocks, _ = capture(tmp_path / "b", TwoBranches(), 3, capture="full", layers="blocks")
    left_out = first_divergence(named, blocks).get("left_out") or {}
    assert "layers_named" not in (left_out.get("not_compared") or [])
