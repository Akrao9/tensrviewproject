"""A row whose JSON-text column holds text that is not JSON (a sender other than this SDK's can write one, as the
server stores any string there): the store's readers read it as the server's Rust detectors did, with that field
absent from the record (no checkpoint on that record, say), and the record carries `columns_not_read` naming the
field and why. Before, `flight.row_to_record` raised: the judge waited at that part for ever and wrote no report,
and a one-read of the store ended in a traceback.

Held through `row_to_record`, through the one-read command line on a store, and through the judge beside a real
server (`_judge_harness.JudgedServer`), with 60 rows sent over DoPut, row 30's `checkpoint_json` "{bad json" and a
gradient spike at step 20. What is not done: the resume rules do not list such a record as not checked; the
mark is on the record, for a reader of the records, and the field reads as absent to every rule.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import flight

RUN = "bad-text"
SDK = Path(__file__).resolve().parents[1]


def _record(step: int) -> dict:
    return {"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": 1, "step": step, "ts": 1000.0 + step,
            "grad_norm": (50.0 if step == 20 else 1.0 + 0.01 * (step % 5)),
            "checkpoint": {"save": {"step": step}} if step == 30 else None}


def _row(step: int) -> dict:
    record = {key: value for key, value in _record(step).items() if value is not None}
    row = flight.record_to_row(record)
    if step == 30:
        row["checkpoint_json"] = "{bad json"
    return row


def test_row_to_record_leaves_out_a_field_whose_text_is_not_json_and_says_so():
    record = flight.row_to_record(_row(30))
    assert "checkpoint" not in record and record["grad_norm"] == 1.0 and record["step"] == 30
    assert list(record[flight.COLUMNS_NOT_READ]) == ["checkpoint"]
    assert record[flight.COLUMNS_NOT_READ]["checkpoint"].startswith("checkpoint_json is not JSON text (")
    # Every JSON-text column alike: the probe, a data block, and extra_json itself.
    row = flight.record_to_row({"schema_version": 1, "run_id": RUN, "rank": 0, "step": 3, "grad_norm": 1.0,
                                "probe": {"a": 1}, "data": {"x": 1}, "unknown": 5})
    row.update(probe_json="{", data_json="[1,", extra_json="nope")
    record = flight.row_to_record(row)
    assert {"probe", "data", "unknown"}.isdisjoint(record) and record["grad_norm"] == 1.0
    assert sorted(record[flight.COLUMNS_NOT_READ]) == ["data", "extra_json", "probe"]
    # A row whose text is JSON is read as before, with no mark.
    assert flight.COLUMNS_NOT_READ not in flight.row_to_record(_row(29))


def test_the_judge_and_a_one_read_take_a_stored_row_whose_checkpoint_text_is_not_json(tmp_path):
    pa = pytest.importorskip("pyarrow")
    fl = pytest.importorskip("pyarrow.flight")
    from _judge_harness import HAS_BINARY, JudgedServer, judged

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    store = tmp_path / "store"
    server = JudgedServer(store, 0, "--flush-steps", "10", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3")
    try:
        rows = [_row(step) for step in range(60)]
        batch = pa.RecordBatch.from_pylist(rows, schema=flight.flight_schema())
        client = fl.FlightClient(server.endpoint)
        try:
            writer, reader = client.do_put(fl.FlightDescriptor.for_path("runs", RUN, "rank=0"), batch.schema)
            metadata = {"schema_version": 2, "run_id": RUN, "rank": 0, "min_step": 0, "max_step": 59,
                        "end_byte_offset": 1000}
            writer.write_with_metadata(batch, pa.py_buffer(json.dumps(metadata).encode()))
            writer.done_writing()
            while reader.read() is not None:
                pass
            writer.close()
        finally:
            client.close()
        deadline = time.monotonic() + 90
        while not judged(store, RUN, {0: 59}):
            assert time.monotonic() < deadline, "the judge gave no report through step 59:\n" + "\n".join(server.err)
            time.sleep(0.1)
    finally:
        assert server.terminate() == 0
    report = json.loads((store / "runs" / RUN / "rank=0" / "incidents.json").read_text(encoding="utf-8"))
    assert [(i["kind"], i["step"]) for i in report["incidents"]] == [("grad_spike", 20)], report["incidents"]
    assert report["last_step"] == 59
    # What the judge judged is the records with no checkpoint on row 30.
    plain = [{key: value for key, value in _record(step).items() if value is not None and key != "checkpoint"}
             for step in range(60)]
    folder = store / "runs" / RUN
    stored = ev.load_records(folder / "rank=0", all_attempts=True)
    assert [sorted(r.get(flight.COLUMNS_NOT_READ, {})) for r in stored if r["step"] == 30] == [["checkpoint"]]
    assert ev.build_evidence(folder / "rank=0")["incidents"] == ev.build_evidence(plain)["incidents"]
    # The one-read command line on the store: no traceback, the spike in its summary.
    done = subprocess.run([sys.executable, "-m", "tensorquill", str(folder), "--rank", "0", "-o",
                           str(tmp_path / "one.json")], capture_output=True, text=True, timeout=300, cwd=tmp_path,
                          env={**__import__("os").environ, "PYTHONPATH": str(SDK / "src")})
    assert done.returncode == 0 and "Traceback" not in done.stderr, done.stdout + done.stderr
    assert "grad_spike" in done.stdout or "Gradient spike" in done.stdout, done.stdout
