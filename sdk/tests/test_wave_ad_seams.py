"""Seams of wave AD: where two lanes meet and neither could test the join in its own tree.

1. The step capture stopped at: lane AD4 gave the heartbeat `stop_capture(reason, step=)`, and the
   one call in `capture.py`, lane AD3's file, is made here.
2. `divergence.py` (lane AD5) reads `evidence.run_of`, the public name lane AD1 added.
3. `runs._judged_to_step` (lane AD5) reads the step from the keys lane AD1's watchers write.
4. `moe_source` from an actual report in a store: the judge beside a real server writes it in the rank's
   `incidents.json`, and the reader of that report passes it on (lane AD7's reader did not).
5. Rows of distinct steps sent out of order inside one part: the four measurement blocks of the judge's
   report against Python's on the records the server holds (the author's requirement for the trial).
6. The four measurement blocks of a run with a resumed attempt: those of the page's reference functions
   on the records `build_evidence` judges.

4 and 5 need the built server and pyarrow; 6 needs neither.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import time
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import divergence, evidence as ev, runs

from _judge_harness import HAS_BINARY, bearer

# pyarrow is asked for inside `_live` and `_send`, so the tests that need neither run without it.
needs_server = pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")
BLOCKS = ev.MEASUREMENT_BLOCKS


# --- 1 ------------------------------------------------------------------------------------------

class Beat:
    def __init__(self) -> None:
        self.told: list[tuple[str, Any]] = []

    def stop_capture(self, reason, step="not given"):
        self.told.append((reason, step))


@pytest.mark.parametrize("steps,expected", [(0, None), (1, 0), (3, 2)])
def test_a_stopped_session_tells_its_heartbeat_the_last_step_it_committed(tmp_path, steps, expected):
    """Fail before the seam: the call gave no step, so the beat carried null even after steps."""
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    session = tensorquill.init(model, run_id="seam-stop", every=1, sink=tensorquill.JsonlSink(tmp_path / "seam.rank0.jsonl"))
    try:
        for _ in range(steps):
            opt.zero_grad()
            model(torch.ones(2, 4)).sum().backward()
            opt.step()
        beat = session._sink.heartbeat = Beat()
        session._stop(RuntimeError("the sink failed"), reason="sink_error")
        assert beat.told == [("sink_error", expected)]  # step 0 is a step; none committed is None
    finally:
        session.close()


# --- 2 ------------------------------------------------------------------------------------------

def test_divergence_reads_the_public_name():
    source = inspect.getsource(divergence)
    assert "_run_of" not in source and "run_of(" in source
    assert ev.run_of({"run_id": "a"}) == ev._run_of({"run_id": "a"})


# --- 3 ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("document,expected", [
    ({"freshness": {"current": False, "judged_to_step": 40, "records_to_step": 60, "why": "records_newer"},
      "detection": {"source": "server", "state": "current", "report_last_step": 99}}, 40),
    ({"freshness": {"current": False, "judged_to_step": None, "records_to_step": 60, "why": "nothing_judged"}}, None),
    ({"detection": {"source": "server", "state": "current", "report_last_step": 12}}, 12),
    ({"detection": {"source": "server", "state": "waiting", "report_last_step": 12}}, 12),  # the last current report
    ({"detection": {"source": "python", "report_last_step": 5, "stored_last_step": 30}}, 30),  # judged here, from the parts
    ({"detection": {"source": "python"}}, None),
    ({}, None),
    ({"detection": {"source": "server", "report_last_step": True}}, None),
])
def test_runs_takes_the_judged_step_from_what_the_watchers_write(document, expected):
    """Fail before the seam on the rows with `freshness`, a waiting server report and the Python
    fallback: `runs` read only a current server report's step."""
    assert runs._judged_to_step(document) == expected


# --- 4 and 5: the real server ----------------------------------------------------------------------

RUN = "seam-live"


def _send(endpoint: str, records: list[dict]) -> None:
    """One `DoPut` stream holding one batch (metadata version 3, `ProofSource`): the records in the order given, as one
    part."""
    import pyarrow as pa
    import pyarrow.flight as flight
    from conftest import ProofSource
    from tensorquill.flight import SCHEMA_VERSION, records_to_batch

    client = flight.FlightClient(endpoint)
    try:
        batch, proof = ProofSource(RUN).prove(records_to_batch(records), 100 * len(records))
        writer, reader = client.do_put(flight.FlightDescriptor.for_path("runs", RUN, "rank=0"), batch.schema,
                                       flight.FlightCallOptions(timeout=60.0, headers=bearer(endpoint)))
        steps = [r["step"] for r in records]
        metadata = {"schema_version": SCHEMA_VERSION, "run_id": RUN, "rank": 0, "end_byte_offset": 100 * len(records),
                    "min_step": min(steps), "max_step": max(steps), "sender_attempt": 1, **proof}
        writer.write_with_metadata(batch, pa.py_buffer(json.dumps(metadata).encode()))
        writer.done_writing()
        while reader.read() is not None:
            pass
        writer.close()
    finally:
        client.close()


def _live(tmp_path: Path, records: list[dict]) -> tuple[dict, list[dict], Path]:
    """Rank 0's report after `records` were sent as one part to a server with the judge beside it
    (`_judge_harness.start_server`), judged through the newest step stored, and the server stopped; the
    records it stored, and the rank's folder. The newest step sent is always stored: a row is dropped only
    when its step is not above one the attempt already holds."""
    pytest.importorskip("pyarrow.flight")
    from _judge_harness import judged, start_server
    from test_flight_e2e import stored_records

    store = tmp_path / "store"
    last = max(int(r["step"]) for r in records)
    server = start_server(store)
    try:
        _send(server.endpoint, records)
        deadline = time.monotonic() + 60
        while not judged(store, RUN, {0: last}):
            assert time.monotonic() < deadline, f"no report of the judge through step {last}"
            time.sleep(0.05)
    finally:
        server.terminate()  # writes what it holds, and the last status
    folder = store / "runs" / RUN / "rank=0"
    return json.loads((folder / "incidents.json").read_text()), stored_records(store, RUN), folder


def _row(step: int, **more) -> dict:
    return {"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": 1, "step": step, "ts": 1.0 + step, **more}


@needs_server
def test_moe_source_reaches_a_reader_of_an_actual_server_report(tmp_path):
    """Fail before the seam: the report held `moe_source` and the evidence built from it did not."""
    source = {"r": {"form": "indices", "point": "unknown"}}
    records = [_row(i, moe={"r": [32] * 8}, moe_top_k={"r": 1}, **({"moe_source": source} if i == 0 else {})) for i in range(12)]
    report, stored, folder = _live(tmp_path, records)
    assert len(stored) == 12 and report.get("moe_source") == source  # the report as written in the store
    evidence = ev._report_evidence(folder, ev.read_server_report(folder), ev.read_watchdog(folder.parent / "watchdog.json"))
    assert evidence.get("moe_source") == source
    assert ev.moe_source_words(evidence) == ev.moe_source_words({"moe_source": source}) != {}


LATE = [step for step in range(60) if step % 5 == 2]  # sent three places after their own


def _out_of_order() -> list[dict]:
    """60 distinct steps in one part. Each has a gradient norm and an update size, and every second
    step a weight check and an attention probe, all rising gently with the step. Every fifth row is
    sent three places late, and carries values far from its neighbours' (a gradient norm of a
    million, an update a billion times smaller, a weight norm of a billion, a logit of a million):
    whoever reads those rows, or reads the rows in another order, gives other blocks."""
    rows = []
    for step in range(60):
        late = step in LATE
        level = 1.0 + 0.05 * step
        row = _row(step, grad_norm=1e6 if late else level,
                   update_rms={"w": 1e-3 * level, "v": 1e-12 if late else 1e-3 / level})
        if step % 2 == 0:
            row["weight_norms"] = {"w": 1e9 if late else 5.0 + 0.01 * step, "v": 2.0 + 0.5 * step}
            row["probe"] = {"attention": {"attn.0": {"entropy_share": [0.5, 0.5], "max_logit": [1e6 if late else 4.0 * 1.05 ** step, 1.0]},
                                          "attn.1": {"entropy_share": [0.5, 0.5], "max_logit": [9.0, 1.0]}}}
        rows.append(row)
    order = [step for step in range(60) if step not in LATE]
    for step in LATE:
        order.insert(order.index(step + 1) + 3 if step + 1 in order else len(order), step)
    by_step = {row["step"]: row for row in rows}
    return [by_step[step] for step in order]


def _blocks(document: dict) -> dict:
    return {name: document.get(name) for name in BLOCKS}


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b))
    return a == b


@needs_server
def test_steps_sent_out_of_order_in_one_part_give_the_live_report_the_offline_blocks(tmp_path):
    """The author's requirement for the trial. The server takes the part, and the four measurement
    blocks of the judge's report on it are those of Python on the records the server holds.

    What the server does with such a part, pinned here because the comparison rests on it: a row
    whose step is not above the last step it kept for the attempt is not stored (the rule that
    drops a replayed row). So the rows that arrive late are left out, and what it holds is in
    step order."""
    sent = _out_of_order()
    arrival = [row["step"] for row in sent]
    assert sorted(arrival) == list(range(60)) and arrival != sorted(arrival)       # distinct steps, out of order
    assert all(arrival.index(step) > arrival.index(step + 1) for step in LATE)     # each late row after its successor
    report, stored, _ = _live(tmp_path, sent)
    kept = [int(r["step"]) for r in stored]
    assert kept == [step for step in range(60) if step not in LATE], kept            # the late rows were not stored
    live = _blocks(report)
    python = _blocks(ev.build_evidence(stored))
    assert all(python[name] is not None for name in BLOCKS), python                 # every block is exercised
    assert _same(live, python), {"live": live, "python": python}
    # And the choice of values does bite: the blocks of every row sent, in step order or as they
    # arrived, are other ones, so a judge that had read a late row would not have agreed.
    everything = _blocks(ev.build_evidence(sorted(sent, key=lambda r: r["step"])))
    as_sent = _blocks(ev.build_evidence([dict(row, step=at) for at, row in enumerate(sent)]))
    for name in BLOCKS:
        assert not _same(everything[name], python[name]), name
        assert not _same(as_sent[name], python[name]), name


# --- 6 ------------------------------------------------------------------------------------------
# The case of lane AD10 that the server's report once held across a restart and a resume, held here on
# the Python detectors alone. That a judge fed a run in pieces, or started again on a store, gives what
# `build_evidence` gives on the same records is held by `test_rank_judge.py` (the fed-in-pieces tests).


def _reference():
    """The page's reference functions, `fixtures/rules/make_cases.py`."""
    spec = importlib.util.spec_from_file_location("make_cases", Path(__file__).parent / "fixtures" / "rules" / "make_cases.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _workload(run: str, attempt: int, steps: range, scale: float) -> list[dict]:
    """A run that holds every block: a total norm on every step, update sizes, and a weight check
    and a probe of two attention modules every ten steps. `scale` changes every value."""
    out = []
    for step in steps:
        wobble = 1.0 + (step * 37 % 21) / 100
        record = {"schema_version": 1, "run_id": run, "rank": 0, "attempt": attempt, "step": step, "ts": float(step),
                  "grad_norm": scale * (1.0 + step / 50) * wobble,
                  "update_rms": {"w": scale * 1e-3 * wobble, "v": scale * 1e-3 / (1.0 + step / 40)}}
        if step % 10 == 0:
            record["weight_norms"] = {"w": scale * (5.0 + step / 10), "v": 3.0 + step % 30}
            record["probe"] = {"attention": {"a.0": {"entropy_share": [0.5], "max_logit": [scale * (2.0 + step / 20)]},
                                             "a.1": {"entropy_share": [0.5], "max_logit": [scale * 3.0 * wobble]}}}
        out.append(record)
    return out


def _exact_kind(a: Any, b: Any) -> bool:
    """`_same`, and an integer is an integer in both."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_exact_kind(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_exact_kind(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return isinstance(a, int) == isinstance(b, int) and _same(a, b)
    return a == b


def test_the_blocks_of_a_resumed_run_are_the_reference_functions_on_the_records_judged():
    """A run to step 119, then a second attempt from step 80 with other values: the four blocks are
    those of the page's reference functions on the resolved run (the first attempt's steps 0 to 79,
    then the second's), numbers to one part in 1e12, and the trend is not the first attempt's."""
    run = "ad10-resume"
    first = _workload(run, 1, range(0, 120), 1.0)
    sent = first + _workload(run, 2, range(80, 150), 1.5)
    evidence = ev.build_evidence(sent)
    judged = sorted(ev.resolve_attempts(sent), key=lambda r: int(r["step"]))
    assert [(r["attempt"], r["step"]) for r in judged] == [(1, s) for s in range(80)] + [(2, s) for s in range(80, 150)]
    reference = _reference()
    for block in BLOCKS:
        assert block in evidence, block
        assert _exact_kind(evidence[block], getattr(reference, block)(judged)), block
    assert evidence["gradient_trend"]["points"] == 150 and evidence["gradient_trend"]["last_step"] == 149
    assert evidence["gradient_trend"] != ev.build_evidence(first)["gradient_trend"]
