"""JSON text nested deeper than a reader can take, from outside this process: a stored row's column, a `.jsonl` line,
a report, a status, an evidence file, a client's message. Python's parser recurses once a level, so such text
raised `RecursionError` (about 1,000 levels on Python 3.10 and 3.11, near 20,000 on 3.12), which no reader's
`except ValueError` caught: the judge waited at the part for good, the one-rank command and `compare` ended in a
traceback. And a value that parsed (3,000 levels on 3.12) could break a later recursive step (`copy.deepcopy` in
the judge's own copies, `json.dumps` on output). `tensorquill.jsontext.loads` refuses text nested more than
`DEPTH_LIMIT` levels before parsing it, as a `ValueError`, so each reader treats it as text that does not parse:
a stored column is not read (`ColumnsNotRead`, its kinds not checked), a `.jsonl` line is left out and counted,
a report or status reads as unreadable, a client's line is a parse error.

The depths: 500, 900, 1,500 and 3,000 on each JSON column, and one chosen from `sys.getrecursionlimit()` (twenty
times it) that raises in the parser on every supported Python.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import flight, jsontext

from test_columns_not_read import KINDS, unreadable, _entry

RUN = "deep"
SDK = Path(__file__).resolve().parents[1]
DEEP = 20 * sys.getrecursionlimit()  # raises in json.loads on every supported Python
DEPTHS = [500, 900, 1_500, 3_000, DEEP]


def nested(depth: int) -> str:
    """A JSON object nested `depth` levels: {"a": {"a": ... 1 ...}}."""
    return '{"a":' * depth + "1" + "}" * depth


def test_the_parser_alone_raises_recursion_error_at_this_depth_and_loads_refuses_it_as_a_value_error():
    with pytest.raises(RecursionError):
        json.loads(nested(DEEP))
    for depth in DEPTHS:
        with pytest.raises(jsontext.DeepJSONError) as refused:
            jsontext.loads(nested(depth))
        assert isinstance(refused.value, ValueError)
        with pytest.raises(jsontext.DeepJSONError):
            jsontext.loads(nested(depth).encode())
    assert jsontext.loads(nested(jsontext.DEPTH_LIMIT)) is not None
    # Brackets inside strings are not nesting.
    assert jsontext.loads(json.dumps({"a": "[" * 5_000})) == {"a": "[" * 5_000}


def _records(count: int = 40) -> list[dict]:
    return [{"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": 1, "step": s, "ts": float(s),
             "grad_norm": 50.0 if s == 20 else 1.0 + 0.01 * (s % 5),
             "checkpoint": {"save": {"after_step": s}}, "data": {"batches": 1, "batch_hash": f"h{s}"},
             "system": {"cuda": {"allocated": 100, "total": 1000}}, "probe": {"attention": {}}} for s in range(count)]


@pytest.mark.parametrize("column", flight.JSON_OBJECT_COLUMNS)
@pytest.mark.parametrize("depth", DEPTHS)
def test_a_stored_column_nested_too_deep_is_a_column_not_read_and_nothing_raises(column, depth):
    stored = unreadable(_records(), {10}, column, nested(depth))
    mark = stored[10][flight.COLUMNS_NOT_READ]
    assert list(mark) == [column] and "nested" in mark[column], mark
    got = ev.build_evidence(stored)
    entry = _entry(got, column)
    assert (entry["kinds"], entry["records"], entry["first_step"]) == (KINDS[column], 1, 10)
    assert [(i["kind"], i["step"]) for i in got["incidents"]][:1] == [("grad_spike", 20)]
    # What is made from it is carried by every later step: a deep copy and the evidence's JSON.
    json.loads(ev._evidence_text(copy.deepcopy(got)))
    judge = ev.RankJudge()
    assert judge.feed(stored[:15]) == "ok" and judge.feed(stored[15:]) == "ok"
    assert _entry(judge.evidence(), column) == entry


@pytest.mark.parametrize("depth", DEPTHS)
def test_a_jsonl_line_nested_too_deep_is_a_line_left_out(tmp_path, depth):
    path = tmp_path / f"{RUN}.rank0.jsonl"
    lines = [json.dumps(r) for r in _records()]
    lines[10] = nested(depth)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    records, left_out = ev.read_jsonl(path)
    assert (len(records), left_out) == (39, 1)
    got = ev.build_evidence(path)
    assert got["lines_left_out"] == 1 and json.loads(ev._evidence_text(got))
    done = subprocess.run([sys.executable, "-m", "tensorquill", str(path), "-o", str(tmp_path / "e.json")],
                          capture_output=True, text=True, timeout=300, cwd=tmp_path,
                          env={**os.environ, "PYTHONPATH": str(SDK / "src")})
    assert done.returncode == 0 and "Traceback" not in done.stderr, done.stderr


def test_a_report_a_status_an_evidence_file_and_a_client_line_nested_too_deep_are_unreadable(tmp_path):
    deep = nested(DEEP)
    folder = tmp_path / "runs" / RUN / "rank=0"
    (folder / "attempt=1").mkdir(parents=True)
    (folder / "attempt=1" / "part-00000000-00000009.parquet").write_bytes(b"")
    (folder / "incidents.json").write_text(deep, encoding="utf-8")
    assert ev.read_server_report(folder)["state"] == "unreadable"
    (tmp_path / "runs" / RUN / "watchdog.json").write_text(deep, encoding="utf-8")
    assert ev.read_watchdog(tmp_path / "runs" / RUN / "watchdog.json") is None
    (folder / "attempts.json").write_text(deep, encoding="utf-8")
    assert ev.stored_attempt_order(folder) == (None, "numeric")
    # An evidence file given to compare: refused by name, as a file that does not parse is.
    from tensorquill import compare as compare_module, runs as runs_module

    evidence_file = tmp_path / "x.evidence.json"
    evidence_file.write_text(deep, encoding="utf-8")
    with pytest.raises(runs_module.RunLookupError):
        compare_module._open_evidence_file(evidence_file, None)
    # A client's line to the MCP server: a parse error, and the server goes on.
    from tensorquill import mcp_server

    answer = json.loads(mcp_server.handle_line(None, deep.encode()))
    assert answer["error"]["code"] == mcp_server.PARSE_ERROR


def test_the_judge_and_every_reader_take_rows_nested_too_deep_over_doput(tmp_path):
    pa = pytest.importorskip("pyarrow")
    fl = pytest.importorskip("pyarrow.flight")
    from _judge_harness import HAS_BINARY, JudgedServer, judged

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    records = _records(60)
    rows = [flight.record_to_row(r) for r in records]
    rows[30]["checkpoint_json"] = nested(50_000)
    for column, at in (("extra_json", 31), ("probe_json", 32), ("data_json", 33), ("system_json", 34)):
        rows[at][column] = nested(3_000)
    store = tmp_path / "store"
    server = JudgedServer(store, 0, "--flush-steps", "10", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3")
    try:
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
        deadline = time.monotonic() + 120
        while not judged(store, RUN, {0: 59}):
            assert time.monotonic() < deadline, "the judge gave no report through step 59:\n" + "\n".join(server.err)
            time.sleep(0.1)
    finally:
        assert server.terminate() == 0
    folder = store / "runs" / RUN
    report = json.loads((folder / "rank=0" / "incidents.json").read_text(encoding="utf-8"))
    columns = {i["column"] for i in report["not_checked"] if i["check"] == "columns_not_read"}
    assert columns == {"checkpoint_json", "extra_json", "probe_json", "data_json", "system_json"}, columns
    assert ("grad_spike", 20) in [(i["kind"], i["step"]) for i in report["incidents"]]
    env = {**os.environ, "PYTHONPATH": str(SDK / "src")}

    def run(*argv) -> subprocess.CompletedProcess:
        done = subprocess.run([sys.executable, "-m", "tensorquill", *argv], capture_output=True, text=True,
                              timeout=300, cwd=tmp_path, env=env)
        assert done.returncode == 0 and "Traceback" not in done.stderr, done.stdout + done.stderr
        return done

    run(str(folder), "--rank", "0", "-o", str(tmp_path / "one.json"))
    assert "columns_not_read" in (tmp_path / "one.json").read_text(encoding="utf-8")
    run(str(folder), "--rank", "all", "-o", str(tmp_path / "all.json"))
    json.loads(run("runs", str(store), "--json").stdout)
    plain = tmp_path / "plain" / f"{RUN}-plain.rank0.jsonl"
    plain.parent.mkdir()
    plain.write_text("".join(json.dumps({**r, "run_id": f"{RUN}-plain"}) + "\n" for r in records), encoding="utf-8")
    run("compare", str(folder), str(plain))
    from test_mcp_server import Client

    client = Client(folder, cwd=tmp_path, log=tmp_path / "mcp.log")
    try:
        client.initialize()
        assert "columns_not_read" in json.dumps(client.call("list_incidents"))
        client.call("get_all_ranks_status")
    finally:
        client.kill()
