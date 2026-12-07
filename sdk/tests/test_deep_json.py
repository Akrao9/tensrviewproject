"""JSON text nested deeper than a reader can take, from outside this process: a stored row's column, a `.jsonl` line,
a report, a status, an evidence file, a client's message. Python's parser recurses once a level, so such text
raised `RecursionError` (about 1,000 levels on Python 3.10 and 3.11, near 20,000 on 3.12), which no reader's
`except ValueError` caught: the judge waited at the part for good, the one-rank command and `compare` ended in a
traceback. And a value that parsed (3,000 levels on 3.12) could break a later recursive step (`copy.deepcopy` in
the judge's own copies, `json.dumps` on output). `tensorquill.jsontext.loads` refuses text nested more than
`DEPTH_LIMIT` levels before parsing it, as a `ValueError`, so each reader treats it as text that does not parse:
a stored column is not read (`ColumnsNotRead`, its kinds not checked), a `.jsonl` line is left out and counted,
a report or status reads as unreadable, a client's line is a parse error.

The depths: 500, 900, 1,500 and 3,000 on each JSON column, and twenty times `sys.getrecursionlimit()`, which raised in
the parser up to Python 3.13 and parses on 3.14 (its parser's depth check changed): what is held is ours, that
`loads` refuses each with a `ValueError` on every Python. The parser's `RecursionError`, where it raises one, is
made here by replacing `json.loads`. The scan before the parse is linear in its text whatever it holds (a ratio of
times at two sizes, not a time), and agrees with the parsed depth on generated documents.
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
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
DEEP = 20 * sys.getrecursionlimit()  # raised in json.loads up to Python 3.13
DEPTHS = [500, 900, 1_500, 3_000, DEEP]


def nested(depth: int) -> str:
    """A JSON object nested `depth` levels: {"a": {"a": ... 1 ...}}."""
    return '{"a":' * depth + "1" + "}" * depth


def test_loads_refuses_text_nested_too_deep_as_a_value_error_on_every_python():
    try:
        json.loads(nested(DEEP))  # the parser alone: RecursionError up to 3.13, parsed on 3.14
    except RecursionError:
        pass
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
    from _judge_harness import HAS_BINARY, JudgedServer, bearer, judged
    from conftest import ProofSource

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
        batch, proof = ProofSource(RUN).prove(pa.RecordBatch.from_pylist(rows, schema=flight.flight_schema()), 1000)
        client = fl.FlightClient(server.endpoint)
        try:
            writer, reader = client.do_put(fl.FlightDescriptor.for_path("runs", RUN, "rank=0"), batch.schema,
                                           fl.FlightCallOptions(headers=bearer(server.endpoint)))
            metadata = {"schema_version": flight.SCHEMA_VERSION, "run_id": RUN, "rank": 0, "min_step": 0,
                        "max_step": 59, "end_byte_offset": 1000, **proof}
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


# --- the parser's RecursionError, and the scan's cost ------------------------------------------------------------


def test_a_recursion_error_while_parsing_is_a_value_error_through_a_status_and_a_column(tmp_path, monkeypatch):
    """`loads` turns the parser's `RecursionError` into `DeepJSONError`: here the parser is made to raise it, which
    no depth does on every Python (3.14's parses twenty times the recursion limit), on text the scan lets through."""
    status = tmp_path / "watchdog.json"
    status.write_text('{"schema_version": 1, "run_id": "r", "ranks": []}', encoding="utf-8")
    assert ev.read_watchdog(status) is not None

    def deep_parse(*_args, **_kwargs):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(jsontext.json, "loads", deep_parse)
    with pytest.raises(jsontext.DeepJSONError):
        jsontext.loads('{"schema_version": 1, "run_id": "r", "ranks": []}')
    assert ev.read_watchdog(status) is None
    row = flight.record_to_row(_records(1)[0])
    record = flight.row_to_record(row)
    assert "checkpoint_json" in record[flight.COLUMNS_NOT_READ]
    assert "too deep" in record[flight.COLUMNS_NOT_READ]["checkpoint_json"]


def test_a_million_brackets_never_closed_are_refused_before_the_parse(tmp_path):
    """`'[' * 10**6`: the scan counts the brackets opened and refuses it, through a status and a column alike."""
    text = "[" * 10**6
    with pytest.raises(jsontext.DeepJSONError):
        jsontext.loads(text)
    status = tmp_path / "watchdog.json"
    status.write_text(text, encoding="utf-8")
    assert ev.read_watchdog(status) is None
    row = flight.record_to_row(_records(1)[0])
    row["data_json"] = text
    assert "data_json" in flight.row_to_record(row)[flight.COLUMNS_NOT_READ]


BACKSLASH = chr(92)
ADVERSARIAL = {
    "an unclosed string of escaped quotes": lambda n: "[" * 101 + '"' + (BACKSLASH + '"') * n,
    "a run of backslashes": lambda n: "[" * 101 + '"' + BACKSLASH * (2 * n),
    "quotes": lambda n: "[" * 101 + '"' * (2 * n),
    "a quote and a bracket in turn": lambda n: "[" * 101 + '"[' * n,
    "brackets inside a string": lambda n: "[" * 101 + '"' + "[{" * n + '"' + "]" * 101,
    "brackets nested deep": lambda n: "[" * n + "]" * n,
    "brackets never closed": lambda n: "[" * (2 * n),
}


def _python_lines(text) -> int:
    """How many lines of Python `jsontext` runs to read `text`: the same at every length when it has no loop of its
    own, every pass over the text being one call of a built-in."""
    counted = [0]
    module = jsontext.__file__

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != module:
            return None
        if event == "line":
            counted[0] += 1
        return tracer

    sys.settrace(tracer)
    try:
        jsontext.loads(text)
    except ValueError:
        pass
    finally:
        sys.settrace(None)
    return counted[0]


@pytest.mark.parametrize("name", list(ADVERSARIAL))
@pytest.mark.parametrize("as_bytes", [False, True], ids=["text", "bytes"])
def test_reading_adversarial_text_is_linear_by_its_counted_work(name, as_bytes):
    """The work of the scan, counted, not timed: the same lines of Python at 1,000 and at 16,000 repeats (each pass a
    built-in's, which CPython makes in one pass over its input), and the two steps that make an object an element
    given no more elements than the text has brackets (and one more piece). Before Nov 30, 2026 a text of quotes
    alone made one piece a quote."""
    lines, sizes = [], []
    for n in (1_000, 16_000):
        text = ADVERSARIAL[name](n)
        brackets = sum(text.count(c) for c in "[]{}")
        given = text.encode() if as_bytes else text
        lines.append(_python_lines(given))
        found: list[int] = []
        jsontext.depth_over(given, sizes=found)
        pieces, steps = found
        assert pieces <= brackets + 2 and steps <= brackets, (name, n, pieces, steps, brackets)
        sizes.append(found)
    assert lines[0] == lines[1], (name, lines)


def _best(text, repeat: int = 5) -> float:
    best = math.inf
    for _ in range(repeat):
        started = time.perf_counter()
        try:
            jsontext.loads(text)
        except ValueError:
            pass
        best = min(best, time.perf_counter() - started)
    return best


@pytest.mark.parametrize("name", list(ADVERSARIAL))
def test_reading_adversarial_text_sixteen_times_as_long_takes_less_than_64_times_the_time(name):
    """A backstop against a gross regression only, which a loaded runner cannot flip and a quadratic scan fails in
    seconds: sixteen times the text (1,000 and 16,000 repeats) takes under 64 times the time, the shorter text's best
    of five reads against one read of the longer, or the best of three when that one is over; linear is about 16. The scan before Nov 30, 2026 took 273 times as long for sixteen times an unclosed string of
    escaped quotes (2,000 and 32,000, Apple M1 Pro; 1.15 s at 10,000), and its counted lines were the same at both
    lengths (14), the regular expression's own steps not being lines; this test fails on it in about 10 s."""
    small, large = (ADVERSARIAL[name](n) for n in (1_000, 16_000))
    base = max(_best(small), 1e-6)
    taken = _best(large, repeat=1)
    if taken >= 64 * base:  # a slow moment, or a scan that is not linear: two more reads decide
        taken = min(taken, _best(large, repeat=2))
    assert taken < 64 * base, f"{name}: {taken / base:.1f} times as long for sixteen times the text"


def _depth(value) -> int:
    if isinstance(value, dict):
        return 1 + max((_depth(v) for v in value.values()), default=0)
    if isinstance(value, list):
        return 1 + max((_depth(v) for v in value), default=0)
    return 0


def _document(rng, depth: int):
    """A JSON value up to `depth` deep whose strings hold brackets, quotes and backslashes."""
    pick = rng.random()
    if depth <= 0 or pick < 0.3:
        return rng.choice(["[", "]{", '"', BACKSLASH, BACKSLASH + '"[', "x" * rng.randint(0, 5), 1, None, True, -2.5,
                           chr(233) + "[", "}" * 3])
    if pick < 0.65:
        return [_document(rng, depth - 1) for _ in range(rng.randint(0, 3))]
    return {rng.choice(["a", "[", '"]', BACKSLASH + "{"]) + str(i): _document(rng, depth - 1)
            for i in range(rng.randint(0, 3))}


def test_the_scan_gives_the_depth_the_parser_finds():
    """On 3,000 generated documents, half of them wrapped 92 to 105 times so that they end near the limit, as text,
    as UTF-8 and as UTF-16: over the limit exactly when the parsed value is (a depth counts each list and object)."""
    rng = random.Random(20261130)
    over = 0
    for _ in range(3_000):
        value = _document(rng, rng.randint(0, 6))
        if rng.random() < 0.5:
            for _ in range(rng.randint(92, 105)):
                value = [value] if rng.random() < 0.5 else {"k[": value}
        text = json.dumps(value, ensure_ascii=rng.random() < 0.5)
        want = _depth(json.loads(text)) > jsontext.DEPTH_LIMIT
        over += want
        assert jsontext.depth_over(text) == want == jsontext.depth_over(text.encode()), text[:200]
        assert jsontext.depth_over(text.encode("utf-16")) == want
    assert 300 < over < 1_400, over
