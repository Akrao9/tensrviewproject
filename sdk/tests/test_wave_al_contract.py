"""The cases of `WAVE_AL_CONTRACT.md` (protocol 5): `fixtures/wave_al/cases.json`.

What runs here, on the base and on every lane's tree:

- The document: every case is named on the page, in its section, with the fields its paths need.
- The cases against the prototype (`experiments/protocol-v5/prototype.py`): each case's `row` is
  what the prototype gives, its round trip holds and keeps each map's order. This keeps the cases and
  the page's layout one thing; the prototype is not product code. It is built on protocol 4's row
  functions, frozen beside it in `flight_v4.py` (`flight.py` at `5c286ed`), as it was measured.
- `flight` itself (lane AL-1, merged at `92e471a`): each case's `row` and round trip, and the
  prototype's row on every record of every section 1 and 2 case, `clean_records` included.
- The `python` path: `build_evidence` on each case's `records` reports what its `expect` says. The
  cases' Rust paths (`rust_raw`, `rust_raw_v4`, `rust_sdk`) went with the Rust detectors; their
  expectations stay in the case file, read by no test.
- Pins: where the base already reports on `records` what the contract asks (`expect`), the python
  path is an ordinary test, so no lane can move it.
- Targets: where the base does not (a refused entry today, the scalar-only record; the row layout
  until lane AL-1 landed), the test is a strict expected failure (`xfail(strict=True)`, as the repository marks work a lane
  has not landed). The lane named in its reason turns it into an ordinary test by removing the mark
  when its change makes it pass; a target that passes before that fails the run (strict).
- Section 4 (step 2, merged at 0826958): scalar-only records are never a training step (the Python
  path is test_scalar_record_readers.py's), and a live server fed by `send_file`, with the judge
  beside it, stores them apart and judges the training records alone (the cases that name it but no
  lane's server test reads: `scalar_record_keys`, `scalar_not_a_training_step`).
- Section 4.8, on `tensorquill.init` and `Session.log` themselves (a value logged late inside a compiled
  function before the flush for a newly trainable parameter, and its eager twin): held by
  `test_scalar_log_late.py`, which runs the same scenario and asserts more.

Since step 2 landed every target of the wave's two steps passes on the joined tree (0826958) and is an
ordinary test. The owner's two turns of lane AL-5's decisions (Nov 24; contract rows S9 and S10) and
the turn of lane AL-1′'s decision 6 (row S13) were targets too, strict expected failures until those
changes were joined: `test_step_none_is_the_same_as_leaving_step_out`,
`test_flush_writes_the_pending_scalar_only_records` and
`test_a_batch_s_min_and_max_step_count_its_training_rows_only`. They are ordinary tests since the
join, and no test in this file is an expected failure.

The live server needs the server binary (`TENSORQUILL_SERVER_BIN`, or one built under `server/target`)
and is skipped without it; anything that needs pyarrow is skipped without it (CI's plain jobs have none).
The other live-server cases, `runs` and MCP paths are the lanes' own tests (contract section 9).
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import conftest
import pytest

from tensorquill import evidence

ROOT = Path(__file__).parents[2]
DOCUMENT = json.loads((Path(__file__).parent / "fixtures" / "wave_al" / "cases.json").read_text())
CASES = DOCUMENT["cases"]
EXPERIMENTS = ROOT / "experiments" / "protocol-v5"
ROWS = [c for c in CASES if c["section"] in (1, 2)]
SCALAR = [c for c in CASES if c["section"] == 4]
LANE_PY = "lane AL-4' (evidence.py, step 2): an entry the column cannot hold is absent to every detector, contract section 1.5"
LANE_PY_NO_LAYER = ("lane AL-4' (evidence.py, step 2): an entry that is not an object is absent, and a row whose only "
                    "layers are such entries holds no layer (the owner's approved change, Nov 24), contract sections 1.5 and 7")
# Targets whose lanes have landed: they pass on the joined tree and are ordinary tests now. A case's
# `today` stays the base's (f71d8e0), so the mark is decided here, not by `today == expect`.
LANDED = {
    ("layers_entry_not_object", "python"),  # lane AL-4', merged at 0826958 (step 2)
    ("layers_value_not_object", "python"),  # lane AL-4', merged at 0826958 (step 2)
    ("layers_only_entries_not_object", "python"),  # lane AL-4', merged at 0826958 (step 2; row S5)
}


def _prototype():
    spec = importlib.util.spec_from_file_location("prototype_v5", EXPERIMENTS / "prototype.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_document_and_the_page():
    assert DOCUMENT["contract"] == "WAVE_AL_CONTRACT.md"
    assert len(DOCUMENT["base"]) == 40
    names = [c["name"] for c in CASES]
    assert len(names) == len(set(names))
    for case in CASES:
        assert case["section"] in (1, 2, 4), case["name"]
        assert case["paths"], case["name"]
        if case["section"] in (1, 2):
            assert {"row", "expect", "today", "records"} <= set(case), case["name"]
        else:
            assert {"expect", "records"} <= set(case), case["name"]
    page = conftest.contract_page(DOCUMENT["contract"])  # last: with no page here, the checks above have run
    for case in CASES:
        assert f"`{case['name']}`" in page, case["name"]
    assert "Where each decision stands" in page


def test_the_measurements_the_page_cites_are_recorded():
    for name in ("captures.json", "fixtures.json", "live.json", "ack.json", "live64.json", "decode.json"):
        assert (EXPERIMENTS / "results" / name).is_file(), name
    captures = json.loads((EXPERIMENTS / "results" / "captures.json").read_text())
    assert len(captures) == 7
    for name, found in captures.items():
        trip = found["round_trip"]
        assert trip["not_equal_count"] == 0 and trip["order_differs_count"] == 0, name
    fixtures = json.loads((EXPERIMENTS / "results" / "fixtures.json").read_text())
    for name, found in fixtures.items():
        assert found["differs_count"] == found["raised_count"] == found["order_differs_count"] == 0, name
    live = json.loads((EXPERIMENTS / "results" / "live.json").read_text())
    assert live["order"]["kept"] is True
    assert live["watermark"]["lost"] == [4, 5, 6, 7, 8, 9]


@pytest.mark.parametrize("case", ROWS, ids=[c["name"] for c in ROWS])
def test_the_prototype_gives_each_row(case):
    """The case's `row` is the prototype's: the layout the page states, in one place."""
    pa = pytest.importorskip("pyarrow")

    p5 = _prototype()
    record = next(r for r in case["records"] if r["step"] == case["row_step"])
    row = p5.record_to_row_v5(copy.deepcopy(record))
    want = case["row"]
    for column in ("layers", "moe_stats", "probe_maps", "probe_histograms"):
        if column in want:
            got = None if row[column] is None else [[name, _jsonable(v)] for name, v in row[column]]
            assert got == want[column], column
    if "probe_json" in want:
        assert row["probe_json"] == want["probe_json"]
    assert (json.loads(row["extra_json"]) if row.get("extra_json") else None) == want["extra"]
    back = p5.row_to_record_v5(pa.RecordBatch.from_pylist([row], schema=p5.flight_schema_v5()).to_pylist()[0])
    assert back == record and want["round_trip"] is True
    for key in ("layers", "moe_stats"):
        assert list(back.get(key) or {}) == list(record.get(key) or {}), key
    probe = record.get("probe")
    if isinstance(probe, dict):
        for key in ("attention", "histograms"):
            assert list((back["probe"] or {}).get(key) or {}) == list(probe.get(key) or {}), key


def test_the_prototype_gives_the_scalar_record_row():
    """Section 4.4: a scalar-only record's row carries `seq` and `record_version` 2, nothing in
    `extra_json` (`record` comes back from `seq`), and reads back as the record."""
    pa = pytest.importorskip("pyarrow")
    p5 = _prototype()
    case = next(c for c in SCALAR if c["name"] == "scalar_record_keys")
    record = next(r for r in case["records"] if r.get("schema_version") == 2)
    assert list(record) == case["expect"]["keys"]
    row = p5.record_to_row_v5(copy.deepcopy(record))
    assert (row["seq"], row["record_version"], row["schema_version"], row["extra_json"]) == (0, 2, 2, None)
    assert case["row"] == {"seq": 0, "record_version": 2, "schema_version": 2, "extra": None, "round_trip": True}
    back = p5.row_to_record_v5(pa.RecordBatch.from_pylist([row], schema=p5.flight_schema_v5()).to_pylist()[0])
    assert back == record


def _jsonable(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return value


@pytest.mark.parametrize("case", ROWS, ids=[c["name"] for c in ROWS])
def test_flight_gives_the_row(case):
    """Lane AL-1's (landed at 92e471a): `flight.record_to_row` gives the case's row in protocol 5's
    layout, and `row_to_record` gives the record back."""
    pytest.importorskip("pyarrow")  # flight_schema() imports it; CI's plain jobs have none
    from tensorquill import flight

    record = next(r for r in case["records"] if r["step"] == case["row_step"])
    names = flight.flight_schema().names
    assert "layers" in names and "layers_json" not in names and "probe_maps" in names
    row = flight.record_to_row(copy.deepcopy(record))
    want = case["row"]
    for column in ("layers", "moe_stats", "probe_maps", "probe_histograms"):
        if column in want:
            got = None if row[column] is None else [[name, _jsonable(v)] for name, v in row[column]]
            assert got == want[column], column
    assert (json.loads(row["extra_json"]) if row.get("extra_json") else None) == want["extra"]
    assert flight.row_to_record(row) == record


@pytest.mark.parametrize("case", ROWS, ids=[c["name"] for c in ROWS])
def test_flight_gives_the_prototype_s_row_on_every_record(case):
    """`flight.record_to_row` gives the measured prototype's row, every column, on every record of the
    case (`records` and `clean_records`), so section 6's prototype figures are the product's layout.
    The prototype's `seq` is step 2's (section 4.4): not in step 1's schema, compared once it is."""
    pytest.importorskip("pyarrow")
    from tensorquill import flight

    p5 = _prototype()
    assert set(p5.flight_schema_v5().names) ^ set(flight.flight_schema().names) <= {"seq"}
    for record in [*case["records"], *(case.get("clean_records") or [])]:
        row = flight.record_to_row(copy.deepcopy(record))
        prototype = p5.record_to_row_v5(copy.deepcopy(record))
        assert set(prototype) ^ set(row) <= {"seq"}, record["step"]
        for column in set(row) & set(prototype):
            assert _jsonable(row[column]) == _jsonable(prototype[column]), (record["step"], column)


def _brief(incident: dict) -> dict:
    out = {"kind": incident["kind"], "step": incident.get("step")}
    for key in ("layers", "modules", "gradients", "routers", "router", "parameters", "experts"):
        if key in incident:
            value = incident[key]
            out[key] = sorted(value) if isinstance(value, dict) else value
    return out


def _engine(path: str, records: list[dict], kinds: list[str]) -> dict:
    built = evidence.build_evidence(copy.deepcopy(records), detectors="python")
    return {"incidents": [_brief(i) for i in built["incidents"]],
            "kind_checks": {k: (built["kind_checks"].get(k) or {}).get("value") for k in kinds},
            "run_state": (built.get("run_state") or {}).get("state")}


# The cases whose `python` path another test runs on the same records with the same comparison, and so not
# run here: section 1.5's layers, by test_layers_and_moe_fields.py.
PYTHON_HELD_ELSEWHERE = {"layers_entry_not_object", "layers_value_not_object", "layers_only_entries_not_object"}


def _engine_params():
    out = []
    for case in ROWS:
        path = "python"
        if path not in case["paths"] or path not in case["expect"] or case["name"] in PYTHON_HELD_ELSEWHERE:
            continue
        pinned = case["today"].get(path) == case["expect"][path]
        landed = (case["name"], path) in LANDED
        marks = []
        if not pinned and not landed:
            reason = LANE_PY_NO_LAYER if case["name"] == "layers_only_entries_not_object" else LANE_PY
            marks.append(pytest.mark.xfail(strict=True, reason=reason))
        kind = "pin" if pinned else "landed" if landed else "target"
        out.append(pytest.param(case, path, marks=marks, id=f"{case['name']}-{path}-{kind}"))
    return out


@pytest.mark.parametrize(("case", "path"), _engine_params())
def test_each_engine_reports_what_the_clean_records_give(case, path):
    """On `records` the Python detectors must report what they report on `clean_records` (section 1 and
    2's invariant: the evidence does not change shape). A pin holds on the base already."""
    want = case["expect"][path]
    if "raises" in want:
        pytest.fail(f"the clean records raise: {want['raises']}")
    got = _engine(path, case["records"], sorted(want.get("kind_checks", {})))
    assert got["incidents"] == want["incidents"]
    assert got["kind_checks"] == want["kind_checks"]
    assert got["run_state"] == want["run_state"]


LEFT_OUT = "left out the scalar"
# --- Section 4 on a live server (step 2, merged at 0826958) ------------------------------------------


def _needs_server() -> None:
    pytest.importorskip("pyarrow")
    from _judge_harness import HAS_BINARY

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")


def _training(records: list[dict]) -> list[dict]:
    return [r for r in records if r.get("record") != "scalars"]


# The cases that name the live server and that no lane's server test reads (AL-2' reads the three of
# section 4.5 in its own files).
SCALAR_LIVE = [c for c in SCALAR if "live_server" in c["paths"]
               and c["name"] in ("scalar_record_keys", "scalar_not_a_training_step")]


# The kinds a rank's report does not carry: read from other files (Flight Recorder dumps, TrainCheck), across
# ranks, or from the server's status.
NOT_IN_A_REPORT = {"collective_desync", "collective_hang", "duplicate_batches", "job_stalled", "memory_imbalance",
                   "rank_silent", "traincheck_violation", "replica_activation_mismatch"}


@pytest.mark.parametrize("case", SCALAR_LIVE, ids=[c["name"] for c in SCALAR_LIVE])
def test_a_scalar_record_on_a_live_server_is_stored_apart_and_never_judged(case, tmp_path):
    """The case's `live_server` path: the records as one rank's `.jsonl`, sent by `flight.send_file` to a
    server with the judge beside it. Every line is acknowledged; the training rows are in `part-*` files
    and the scalar-only rows only in `scalars-*` objects, read back as the records; the judge's
    `incidents.json` is the report of the training records alone, through their last step."""
    import time

    _needs_server()  # before any pyarrow import: CI's plain jobs have none, and skip here
    import pyarrow.parquet as pq

    from _judge_harness import start_server
    from tensorquill import flight

    records = copy.deepcopy(case["records"])
    training, scalars = _training(records), [r for r in records if r.get("record") == "scalars"]
    run_id = records[0]["run_id"]
    path = tmp_path / f"{run_id}.rank0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    store = tmp_path / "store"
    server = start_server(store, "--watchdog-seconds", "0.5", "--flush-seconds", "0.3")
    try:
        assert flight.send_file(path, server.endpoint, run_id, 0, timeout=30) is True
        last = max(r["step"] for r in training)
        report_path = store / "runs" / run_id / "rank=0" / "incidents.json"
        deadline, report = time.monotonic() + 30, None
        while time.monotonic() < deadline:
            try:
                report = json.loads(report_path.read_text())
            except (OSError, ValueError):
                report = None
            if report and report.get("last_step") == last:
                break
            time.sleep(0.05)
    finally:
        server.terminate()
    assert report is not None and report["last_step"] == last
    assert last == case["expect"].get("last_training_step", last)
    want = evidence.build_evidence(copy.deepcopy(training))
    assert [_brief(i) for i in report["incidents"]] == [_brief(i) for i in want["incidents"]]
    # Both ways: a report carries the 27 kinds read from step records (`SERVER_KINDS`), each entry whole as
    # `build_evidence` gives it, and not the eight read from elsewhere or across ranks, which it cannot carry.
    assert set(report["kind_checks"]) == set(evidence.SERVER_KINDS)
    assert set(want["kind_checks"]) - set(report["kind_checks"]) == NOT_IN_A_REPORT
    assert {k: report["kind_checks"][k] for k in evidence.SERVER_KINDS} == \
        {k: want["kind_checks"][k] for k in evidence.SERVER_KINDS}
    parts = sorted((store / "runs" / run_id).rglob("part-*.parquet"))
    stored_steps = sorted(s for p in parts for s in pq.read_table(p, columns=["step"]).column(0).to_pylist())
    assert stored_steps == sorted(r["step"] for r in training)
    # Read back as every reader reads a store (the seam left one listing, `evidence`'s; `flight` has none).
    assert sorted((store / "runs" / run_id).rglob("scalars-*.parquet")), "no scalars-* object stored"
    stored = evidence.load_records(store / "runs" / run_id, scalars=True, all_attempts=True)
    assert evidence.set_apart_scalars(stored)[1] == scalars



# --- The owner's decisions on lane AL-5's step 2 (Nov 24; contract rows S9 and S10) ---------------------

LANE_STEP_NONE = ("lane AL-5 (capture.py), after step 2: step=None is no step, the same as leaving step= out "
                  "(the owner, Nov 24; contract row S10, section 4.2)")
LANE_FLUSH = ("lane AL-5 (capture.py), after step 2: flush() writes the pending scalar-only records, also with no "
              "step in memory (the owner, Nov 24; contract row S9, section 4.2)")
CASE = {c["name"]: c for c in SCALAR}


def _session(every: int = 4):
    import torch
    from torch import nn

    import tensorquill

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1))
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=every, run_id="al_owner", heartbeat_seconds=None,
                               stack_seconds=None)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)

    def step():
        model(torch.randn(8, 4)).pow(2).mean().backward()
        opt.step()  # the TensorQuill step ends here (auto_step)
        opt.zero_grad()

    return session, sink, step


def _seen(sink) -> list[tuple]:
    """What a reader reads of each record: its kind, step, `seq` and scalars (never `ts`)."""
    return [(r.get("record"), r.get("step"), r.get("seq"), r.get("scalars")) for r in list(sink.records)
            if "step" in r]


def _no_step_run(scenario: str, step_none: bool):
    """Section 4.2 (row S10): one scenario, logging with no `step=` or with `step=None`, then one
    `log(..., step=7)`. Returns what the sink holds and the left-out warnings."""
    import warnings

    named = {"step": None} if step_none else {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session, sink, step = _session()
        try:
            if scenario == "before_the_first_step":
                session.log({"train/x": 1.5}, **named)  # pending: on step 0's own record
                step()
            elif scenario == "eval_with_a_step_in_memory":
                step()
                with session.phase("eval"):
                    session.log({"eval/x": 1.5}, **named)  # on the newest step, step 0
            elif scenario == "eval_before_the_first_step":
                with session.phase("eval"):
                    session.log({"eval/x": 1.5}, **named)  # left out, with section Q5's one warning
                step()
            session.log({"eval/y": 2.5}, step=7)  # the first scalar-only record: seq 0
        finally:
            session.close()
    return _seen(sink), [str(w.message) for w in caught if LEFT_OUT in str(w.message)]


NO_STEP_SCENARIOS = CASE["scalar_log_step_none_is_no_step"]["expect"]["scenarios"]


@pytest.mark.parametrize("scenario", NO_STEP_SCENARIOS)
def test_step_none_is_the_same_as_leaving_step_out(scenario):
    """Case `scalar_log_step_none_is_no_step`: `log(values, step=None)` records exactly what
    `log(values)` does, in every place a value with no `step=` can go; it writes no scalar-only record
    and takes no `seq`. At 0826958 `step=None` raises `TypeError` (lane AL-5's decision 1, turned)."""
    without, without_warned = _no_step_run(scenario, step_none=False)
    with_none, none_warned = _no_step_run(scenario, step_none=True)
    assert with_none == without
    assert none_warned == without_warned
    scalar_only = [r for r in with_none if r[0] == "scalars"]
    assert [(r[1], r[2]) for r in scalar_only] == [(7, 0)]


def _flushed_scalar_records(sink, seconds: float = 5.0) -> list[tuple]:
    """The scalar-only records the writer has taken, waiting up to `seconds` for the first: `flush()`
    queues its block for the writer thread and does not wait (never a timing)."""
    import time

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        found = [r for r in _seen(sink) if r[0] == "scalars"]
        if found:
            time.sleep(0.05)  # anything queued with it lands in the same block
            return [r for r in _seen(sink) if r[0] == "scalars"]
        time.sleep(0.01)
    return []


FLUSH_SETUPS = CASE["scalar_flush_writes_pending_records"]["expect"]["setups"]
# The setups lane AL-5's turn of decision 4 had to make pass (row S9). Decided here, not by `today`;
# emptied at the join, where its change landed.
FLUSH_WAITING: set[str] = set()


def _flush_param(name: str):
    marks = [pytest.mark.xfail(strict=True, raises=AssertionError, reason=LANE_FLUSH)] if name in FLUSH_WAITING else []
    return pytest.param(name, id=name, marks=marks)


@pytest.mark.parametrize("setup", [_flush_param(n) for n in FLUSH_SETUPS])
def test_flush_writes_the_pending_scalar_only_records(setup):
    """Case `scalar_flush_writes_pending_records`: a scalar-only record logged with `step=` reaches
    the sink at the next `flush()`, before `close()`, with steps in memory or none (no step ever, or
    none since the last flush), and is written once. With steps in memory it goes with their block, as
    at 0826958 (a pin); with none in memory it waited for the next block or `close()` (lane AL-5's
    decision 4, turned)."""
    spec = FLUSH_SETUPS[setup]
    session, sink, step = _session(every=4)
    try:
        for _ in range(spec["steps_before"]):
            step()
        if spec["flush_before"]:
            session.flush()
        session.log({"eval/x": 1.5}, step=spec["step"])
        session.flush()
        before_close = _flushed_scalar_records(sink)
    finally:
        session.close()
    want = [("scalars", spec["step"], 0, {"eval/x": 1.5})]
    assert before_close == want
    assert [r for r in _seen(sink) if r[0] == "scalars"] == want


# --- The owner's turn of lane AL-1′'s decision 6 (Nov 24; contract row S13) -----------------------------

LANE_METADATA = ("lane AL-1' (flight.py), after its seam: a batch's min_step and max_step are its training rows' "
                 "range, and a batch of scalar-only rows alone carries what a batch with no steps does (the "
                 "owner, Nov 24; contract row S13)")


def _sent_batches(tmp_path: Path, first: list[dict], then: list[dict]) -> list[dict]:
    """`first` sent by a `FlightSender` to the repository's stand-in server, then `then` appended and
    sent by a second sender from the saved offset, whose stream opens with the batch that asks for the
    store (no rows, no steps). Returns every batch's metadata as the stand-in records it."""
    import subprocess
    import sys

    from tensorquill.flight import FlightSender

    run_id = first[0]["run_id"]
    store = tmp_path / "stand-in-store"
    store.mkdir()
    script = Path(__file__).with_name("flight_fake_server.py")
    process = subprocess.Popen([sys.executable, str(script), str(store), "0"], stdout=subprocess.PIPE, text=True)
    try:
        endpoint = f"grpc://127.0.0.1:{int(process.stdout.readline())}"
        path = tmp_path / f"{run_id}.rank0.jsonl"
        for records in (first, then):
            with path.open("a") as file:
                file.writelines(json.dumps(r) + "\n" for r in records)
            sender = FlightSender(path, endpoint, run_id, 0, batch_seconds=0.05, poll_seconds=0.02, backoff_cap=0.2)
            assert sender.close() is True
    finally:
        process.kill()
        process.wait(10)
        process.stdout.close()
    return [json.loads(line) for line in (store / "batches.jsonl").read_text().splitlines()]


def test_a_batch_s_min_and_max_step_count_its_training_rows_only(tmp_path):
    """Case `scalar_batch_metadata_counts_training_rows`: a batch holding training rows and a
    scalar-only row carries the training rows' range; a batch of scalar-only rows alone carries the
    same `min_step` and `max_step` as the stream's batch with no steps. At 0826958 both count the
    scalar rows' steps (lane AL-1′'s decision 6, turned)."""
    pytest.importorskip("pyarrow")
    pytest.importorskip("pyarrow.flight")
    case = CASE["scalar_batch_metadata_counts_training_rows"]
    records, expect = copy.deepcopy(case["records"]), case["expect"]
    first, then = records[:expect["sent_first"]], records[expect["sent_first"]:]
    assert len(then) == expect["appended"]
    batches = _sent_batches(tmp_path, first, then)
    assert [b["rows"] for b in batches] == [b["rows"] for b in expect["batches"]]  # the scenario, as the case has it
    mixed, no_steps, scalar_only = batches
    assert (mixed["min_step"], mixed["max_step"]) == (expect["batches"][0]["min_step"], expect["batches"][0]["max_step"])
    assert (scalar_only["min_step"], scalar_only["max_step"]) == (no_steps["min_step"], no_steps["max_step"])
