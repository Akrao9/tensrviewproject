"""A stored row whose JSON-text column (`flight.JSON_OBJECT_COLUMNS`) cannot be read: text that does not parse (or
nests too deep, `test_deep_json.py`), which a sender other than this SDK's can write, or an `extra_json` that is not
an object. Another JSON value (a list, a number, a string, null) in the other columns is the record's value, read
back as it is with no mark, as the server's folder route and every earlier SDK store it. The store's readers read the row with
that column's fields absent, and the record carries `columns_not_read` (a `flight.ColumnsNotRead`), the column to
why. The detectors do not pass such a record over as one that had nothing: for each kind whose input travels in
that column (`evidence.COLUMN_KINDS`) the check reads `unavailable`, with a `columns_not_read` entry in
`not_checked` naming the column, how many records and their first and last step, and the run reads `degraded`,
with the reason `not_checked`, which tells "stored but unreadable" from an input never captured (`not_configured`).
An incident found on the records that could be read stands.

Held through `row_to_record`; through `build_evidence` (the smallest case where an unreadable checkpoint column hid a
resume finding; `extra_json` unreadable on one row of 1,000 and on every row; each column with text that does not
parse; each column with a JSON value that is not an object); through the report the judge makes and `read_server_report` reads back; through the judge beside a real
server given rows over DoPut, the one-read command line, the all-ranks view, `runs`, `compare`, the compact file
and the MCP server; and a `.jsonl` record that carries a `columns_not_read` key of its own, which changes nothing.
`test_rank_judge.py` holds the prefix rule on lists that carry such records. Before Nov 30, 2026 the reader raised
at such a row, and then (one commit) read it with the field absent and no check named.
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
from tensorquill import flight

RUN = "bad-text"
SDK = Path(__file__).resolve().parents[1]
# The kinds each column's input feeds, written out here (not read from `evidence.COLUMN_KINDS`, which they hold).
KINDS = {
    "extra_json": ["moe_imbalance", "starved_experts", "grad_spike", "update_spike", "stalled_weights",
                   "loss_scale_trouble", "activation_spike", "activation_drift", "dead_activations", "replica_drift",
                   "non_finite", "routing_entropy_collapse", "replica_activation_mismatch"],
    "layers_json": ["activation_spike", "activation_drift", "dead_activations", "non_finite"],
    "moe_stats_json": ["moe_imbalance"],
    "probe_json": ["attention_collapse", "attention_uniform", "attention_logit_growth"],
    "data_json": ["resume_data_mismatch", "data_stalled", "epoch_order_repeated"],
    "checkpoint_json": ["resume_incomplete", "resume_lr_change"],  # the second since a load inside an attempt places the rate's comparison (Dec 5, 2026)
    "system_json": ["memory_growth", "memory_pressure", "allocator_retries", "hardware_errors", "gpu_throttled"],
}
# JSON values that are not an object: the record's own value in every column but extra_json.
OTHER_VALUES = {"a list": "[1, 2]", "a number": "5", "a string": '"x"', "null": "null"}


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


def unreadable(records: list[dict], places, column: str, text: str = "{bad json") -> list[dict]:
    """`records` with each record at `places` read back from a stored row whose `column` holds `text`, as a
    sender other than this SDK's could have stored it; the others as they are."""
    out = []
    for at, record in enumerate(records):
        if at in places:
            row = flight.record_to_row(record)
            row[column] = text
            out.append(flight.row_to_record(row))
        else:
            out.append(copy.deepcopy(record))
    return out


def _entry(evidence: dict, column: str) -> dict:
    [found] = [i for i in evidence.get("not_checked", ()) if i.get("check") == "columns_not_read" and
               i.get("column") == column]
    return found


# --- the row --------------------------------------------------------------------------------------------------


def test_every_json_text_column_has_its_kinds():
    assert list(flight.JSON_OBJECT_COLUMNS) == list(KINDS) and {c: list(k) for c, k in ev.COLUMN_KINDS.items()} == KINDS


def test_row_to_record_leaves_out_a_column_that_cannot_be_read_and_says_so():
    record = flight.row_to_record(_row(30))
    assert "checkpoint" not in record and record["grad_norm"] == 1.0 and record["step"] == 30
    assert isinstance(record[flight.COLUMNS_NOT_READ], flight.ColumnsNotRead)
    assert list(record[flight.COLUMNS_NOT_READ]) == ["checkpoint_json"]
    assert record[flight.COLUMNS_NOT_READ]["checkpoint_json"].startswith("checkpoint_json is not JSON text (")
    # Every JSON-text column alike, extra_json itself among them. Another JSON value is the record's value, except in
    # extra_json, which holds the record's keys with no column and so only an object.
    row = flight.record_to_row({"schema_version": 1, "run_id": RUN, "rank": 0, "step": 3, "grad_norm": 1.0,
                                "probe": {"a": 1}, "data": {"x": 1}, "unknown": 5})
    row.update(probe_json="{", data_json="[1, 2]", extra_json="null", system_json="5", checkpoint_json='"x"')
    record = flight.row_to_record(row)
    assert {"probe", "unknown"}.isdisjoint(record) and record["grad_norm"] == 1.0
    assert (record["data"], record["system"], record["checkpoint"]) == ([1, 2], 5, "x")
    assert record[flight.COLUMNS_NOT_READ] == {
        "extra_json": "extra_json holds null, not a JSON object", "probe_json": record[flight.COLUMNS_NOT_READ]["probe_json"]}
    assert record[flight.COLUMNS_NOT_READ]["probe_json"].startswith("probe_json is not JSON text (")
    # A row whose text is a JSON object is read as before, with no mark.
    assert flight.COLUMNS_NOT_READ not in flight.row_to_record(_row(29))


def test_a_value_that_is_not_an_object_travels_in_its_own_column_and_comes_back_unmarked():
    """A record whose `checkpoint`, `data`, `system` or `probe` is not an object is sent in that key's own column,
    as the server's folder route stores it (`fixtures/folder_route/cases.json`), and read back as it was."""
    record = {"schema_version": 1, "run_id": RUN, "rank": 0, "step": 3, "grad_norm": 1.0, "checkpoint": [1],
              "data": 5, "system": "x", "probe": [None]}
    row = flight.record_to_row(record)
    assert {column: row[column] for column in ("checkpoint_json", "data_json", "system_json", "probe_json")} == \
        {"checkpoint_json": "[1]", "data_json": "5", "system_json": '"x"', "probe_json": "[null]"}
    assert row["extra_json"] is None
    back = flight.row_to_record(row)
    assert {key: back[key] for key in ("checkpoint", "data", "system", "probe")} == \
        {"checkpoint": [1], "data": 5, "system": "x", "probe": [None]}
    assert flight.COLUMNS_NOT_READ not in back


# --- the detectors --------------------------------------------------------------------------------------------

FULL = {"model": {"tensors": 4}, "optimizer": {"entries": 2, "step": 5}, "scheduler": {"last_epoch": 5}, "rng": {},
        "data": {}}


def _resumed() -> list[dict]:
    """The smallest resume with a finding: a save after step 5 of every component, and a resume at 6 whose load
    holds the model and the optimizer only."""
    def rec(step, attempt, **more):
        return {"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": attempt, "step": step, "grad_norm": 1.0,
                **more}

    first = [rec(s, 1) for s in range(8)]
    first[5]["checkpoint"] = {"save": {"components": FULL, "after_step": 5}}
    second = [rec(s, 2) for s in range(6, 10)]
    second[0]["checkpoint"] = {"load": {"components": {"model": {}, "optimizer": {"entries": 2}}}}
    return first + second


def test_an_unreadable_checkpoint_column_that_hid_a_resume_finding_reads_not_checked():
    records = _resumed()
    found = ev.build_evidence(records)
    assert [(i["kind"], i["step"], i["changes"][0]["source"]) for i in found["incidents"]] == [
        ("resume_incomplete", 6, "load")]
    assert found["kind_checks"]["resume_incomplete"]["value"] == "checked"
    # The resume's load stored in a checkpoint_json that cannot be read: the resume is not judged, and says so.
    stored = unreadable(records, {8}, "checkpoint_json")
    got = ev.build_evidence(stored)
    assert got["incidents"] == []
    entry = _entry(got, "checkpoint_json")
    assert (entry["kinds"], entry["records"], entry["first_step"], entry["last_step"]) == (["resume_incomplete", "resume_lr_change"], 1, 6, 6)
    assert entry["reason"].startswith("checkpoint_json was stored but could not be read on 1 record (step 6; the first:")
    check = got["kind_checks"]["resume_incomplete"]
    assert (check["value"], check["check"], check["reason"]) == ("unavailable", "columns_not_read", entry["reason"])
    assert got["run_state"]["state"] == "degraded"
    assert any(r["code"] == "not_checked" and "columns_not_read" in r["checks"] for r in got["run_state"]["reasons"])
    # A load never captured is not this: no entry, and the kind reads as it did before.
    never = copy.deepcopy(records)
    del never[8]["checkpoint"]
    other = ev.build_evidence(never)
    assert not [i for i in other.get("not_checked", ()) if i.get("check") == "columns_not_read"]
    assert other["kind_checks"]["resume_incomplete"].get("check") != "columns_not_read"


def _spiky(count: int) -> list[dict]:
    return [{"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": 1, "step": s, "ts": float(s),
             "grad_norm": 50.0 if s == 500 else 1.0 + 0.01 * (s % 7), "step_skipped_by": "caller"
             if s == 3 else None} for s in range(count)]


@pytest.mark.parametrize("places", ["one row of 1,000", "every row"])
def test_an_unreadable_extra_json_names_every_kind_it_holds_and_the_spike_found_stands(places):
    records = [{k: v for k, v in r.items() if v is not None} for r in _spiky(1000)]
    at = {700} if places == "one row of 1,000" else set(range(1000))
    got = ev.build_evidence(unreadable(records, at, "extra_json"))
    entry = _entry(got, "extra_json")
    assert entry["kinds"] == KINDS["extra_json"]
    assert (entry["records"], entry["first_step"], entry["last_step"]) == (
        (1, 700, 700) if places == "one row of 1,000" else (1000, 0, 999))
    for kind in KINDS["extra_json"]:
        assert got["kind_checks"][kind]["value"] == "unavailable", kind
    # grad_norm has a column of its own: the spike on the records read stands, beside its kind read unavailable.
    assert [(i["kind"], i["step"]) for i in got["incidents"]] == [("grad_spike", 500)]
    assert got["kind_checks"]["grad_spike"]["check"] == "columns_not_read"
    # A kind whose input has a column of its own and no part in extra_json is judged as before.
    assert got["kind_checks"]["repeated_steps"]["value"] == "checked"
    # Unhealthy for the spike, and the reason that the run is also degraded, naming the entry.
    assert got["run_state"]["state"] == "unhealthy"
    assert any(r["code"] == "not_checked" and "columns_not_read" in r["checks"] for r in got["run_state"]["reasons"])


def _with_every_column(count: int = 12) -> list[dict]:
    """Records with an input in each JSON-text column of the row."""
    out = []
    for s in range(count):
        out.append({"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": 1, "step": s, "grad_norm": 1.0,
                    "layers": {"blocks.0": {"abs_max": 1.0, "mean": 0.0, "std": 0.5, "zero_frac": 0.0}},
                    "moe": {"r": [5, 4, 6, 5]}, "moe_stats": {"r": {"routed_tokens": 20, "diversity": 0.9}},
                    "probe": {"attention": {"a.0": {"entropy_share": [0.6], "max_logit": [2.0]}}},
                    "data": {"batches": 1, "batch_hash": f"h{s}"}, "checkpoint": {"save": {"after_step": s}},
                    "system": {"cuda": {"allocated": 100, "total": 1000}, "nvml": {"throttle": []}},
                    "replica": None})
    return [{k: v for k, v in r.items() if v is not None} for r in out]


def _stored_with(records: list[dict], column: str, text: str) -> list[dict]:
    """`records` read back from stored rows, the fifth row's `column` holding `text`."""
    if column in ("layers_json", "moe_stats_json"):
        # Protocol 4's columns: a row of that layout holds the statistics as JSON text, not as a typed map.
        stored = []
        for at, record in enumerate(records):
            row = flight.record_to_row(record)
            key = column[:-len("_json")]
            row[column], row[key] = json.dumps(record[key]), None
            if at == 4:
                row[column] = text
            stored.append(flight.row_to_record(row))
        return stored
    return unreadable(records, {4}, column, text)


WRONG = {**{"text that does not parse": "{bad json"}, **{f"extra_json holding {name}": text
                                                         for name, text in OTHER_VALUES.items()}}


@pytest.mark.parametrize("column, wrong", [(column, "text that does not parse") for column in flight.JSON_OBJECT_COLUMNS]
                         + [("extra_json", name) for name in WRONG if name.startswith("extra_json")])
def test_each_column_that_cannot_be_read_is_read_the_same_way(column, wrong):
    records = _with_every_column()
    stored = _stored_with(records, column, WRONG[wrong])
    got = ev.build_evidence(stored)
    entry = _entry(got, column)
    assert (entry["kinds"], entry["records"], entry["first_step"], entry["last_step"]) == (KINDS[column], 1, 4, 4)
    for kind in KINDS[column]:
        assert (got["kind_checks"][kind]["value"], got["kind_checks"][kind]["check"]) == ("unavailable", "columns_not_read")
    assert any(r["code"] == "not_checked" and "columns_not_read" in r["checks"] for r in got["run_state"]["reasons"])
    # The kinds no column of this record holds are judged as before.
    clean = ev.build_evidence(records)
    for kind, check in clean["kind_checks"].items():
        if kind not in KINDS[column] and not (check.get("check") or "").startswith("columns"):
            assert got["kind_checks"][kind]["value"] == check["value"], (column, kind)


_KEY_OF = {"layers_json": "layers", "moe_stats_json": "moe_stats", "probe_json": "probe", "data_json": "data",
           "checkpoint_json": "checkpoint", "system_json": "system"}


@pytest.mark.parametrize("column", list(_KEY_OF))
@pytest.mark.parametrize("value", list(OTHER_VALUES))
def test_a_json_value_that_is_not_an_object_is_the_record_s_value(column, value):
    """A list, a number, a string or null in a column of its own is what the record held: read back with no mark, and
    judged as the same records with that value read from a `.jsonl` file."""
    records = _with_every_column()
    stored = _stored_with(records, column, OTHER_VALUES[value])
    key = _KEY_OF[column]
    as_stored = json.dumps(records[4][key]) if column in ("layers_json", "moe_stats_json") else \
        flight.record_to_row(records[4])[column]
    held = _stored_with(records, column, as_stored)  # the same rows with the record's own text
    assert flight.COLUMNS_NOT_READ not in held[4] and held[4][key] == records[4][key]
    held[4][key] = json.loads(OTHER_VALUES[value])
    assert stored == held
    assert not any(flight.COLUMNS_NOT_READ in r for r in stored)
    assert ev.build_evidence(stored) == ev.build_evidence(held)


def _rolled_back(records: list[dict]) -> list[int]:
    """The places of the rows that do not count: rolled back by a later attempt, or written again."""
    counted = {id(r) for r in ev.resolve_attempts(records)}
    return [i for i, r in enumerate(records) if id(r) not in counted]


def test_a_column_not_read_on_a_row_a_later_attempt_rolled_back_is_a_check_not_made():
    """The resume rules read the last row of each attempt's step, rolled back or not: data_json not read on attempt
    1's step 50 of the golden set "data, up to the first row of a bad resume" turns its resume finding from the same
    step's batch to a lookup, so the entry is there, counts the row as one that does not count, and the data kinds
    read `unavailable`."""
    from test_golden import records

    given = records("data, up to the first row of a bad resume")
    [at] = [i for i in _rolled_back(given) if given[i]["step"] == 50]
    assert given[at]["attempt"] == 1 and "data" in given[at]
    stored = unreadable(given, {at}, "data_json")
    got, clean = ev.build_evidence(stored), ev.build_evidence(given)
    def basis(evidence):
        return [c["basis"] for i in evidence["incidents"] if i["kind"] == "resume_data_mismatch" for c in i["changes"]]

    assert (basis(clean), basis(got)) == (["same_step"], ["lookup"])
    entry = _entry(got, "data_json")
    assert (entry["records"], entry["replaced_records"], entry["first_step"], entry["last_step"]) == (1, 1, 50, 50)
    assert "on a row that does not count" in entry["reason"]
    for kind in KINDS["data_json"]:
        assert got["kind_checks"][kind]["value"] == "unavailable", kind


@pytest.mark.parametrize("column", ["checkpoint_json", "data_json", "extra_json"])
def test_each_column_not_read_on_rows_that_do_not_count_is_counted_in_every_golden_resume(column):
    """On every golden record set with rows that do not count: the column stored unreadable on the last such row
    alone gives the entry, on a row that does not count, and its kinds `unavailable`; on that row and on a later row
    that counts at a step no higher (the resume's), both are counted, one of them on a row that does not count, with
    the lowest and highest step of the two, whatever order they were written in."""
    from test_golden import NAMES, records

    seen = 0
    for name in NAMES:
        given = records(name)
        rolled = _rolled_back(given)
        if not rolled:
            continue
        seen += 1
        after = next(i for i in range(rolled[-1] + 1, len(given))
                     if i not in rolled and given[i]["step"] <= given[rolled[-1]]["step"])
        for places, replaced in (({rolled[-1]}, 1), ({rolled[-1], after}, 1)):
            got = ev.build_evidence(unreadable(given, places, column))
            entry = _entry(got, column)
            steps = [given[i]["step"] for i in places]
            assert (entry["records"], entry["replaced_records"], entry["first_step"], entry["last_step"]) == \
                (len(places), replaced, min(steps), max(steps)), (name, places)
            for kind in KINDS[column]:
                assert got["kind_checks"][kind]["value"] == "unavailable", (name, kind)
    assert seen >= 15, seen


def test_a_jsonl_record_with_a_columns_not_read_key_of_its_own_changes_nothing(tmp_path):
    """The key is the store's reader's mark (`flight.ColumnsNotRead`): a `.jsonl` line that carries a plain
    `columns_not_read` holds an unknown key like any other, read and written back as it is, which no rule reads, on a
    file and through a store's row alike."""
    records = _resumed()
    forged = copy.deepcopy(records)
    forged[8]["columns_not_read"] = {"checkpoint_json": "said by hand"}
    path = tmp_path / f"{RUN}.rank0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in forged), encoding="utf-8")
    want = ev.build_evidence(records)
    for got in (ev.build_evidence(forged), ev.build_evidence(path),
                ev.build_evidence([flight.row_to_record(flight.record_to_row(r)) for r in forged])):
        assert got["incidents"] == want["incidents"] and got["kind_checks"] == want["kind_checks"]
        assert got.get("not_checked") == want.get("not_checked")
    back = flight.row_to_record(flight.record_to_row(forged[8]))
    assert back["columns_not_read"] == {"checkpoint_json": "said by hand"}
    assert not isinstance(back["columns_not_read"], flight.ColumnsNotRead)


def test_the_judge_s_report_carries_the_entry_and_reads_back_equal(tmp_path):
    pytest.importorskip("test_judge_report")
    from test_judge_report import _j5, _read_back

    for name, records in (("resume", unreadable(_resumed(), {8}, "checkpoint_json")),
                          ("extra", unreadable([{k: v for k, v in r.items() if v is not None} for r in _spiky(300)],
                                               {100, 200}, "extra_json"))):
        assert _j5(tmp_path / name, records) == [], name
        got, want, report = _read_back(tmp_path / f"{name}-again", records)
        assert [i for i in report["not_checked"] if i["check"] == "columns_not_read"] == \
            [i for i in want["not_checked"] if i["check"] == "columns_not_read"]
        assert got["run_state"] == want["run_state"]
        assert any(r["code"] == "not_checked" and "columns_not_read" in r["checks"] for r in got["run_state"]["reasons"])


# --- a real server, its judge and every reader -----------------------------------------------------------------


NOT_OBJECTS = "convert_values_that_are_not_objects_in_the_json_columns"


def test_values_that_are_not_objects_store_alike_by_either_route_and_are_judged_as_the_file(tmp_path):
    """The folder route's case of a `checkpoint`, `data`, `system` and `probe` that are not objects
    (`fixtures/folder_route/cases.json`), among ordinary steps: `tensorquill-server --records` and the Python
    sender (`flight.send_file`) store the same rows, the records read back from either store are the file's, and
    `build_evidence` on either store gives the evidence of the file."""
    pytest.importorskip("pyarrow.flight", reason="pyarrow is not installed")
    from test_lane_gz_server import BINARY, _Folder, _Listening, _rows, _wait

    if BINARY is None or not BINARY.is_file():
        pytest.skip("tensorquill-server is not built")
    cases = json.loads((SDK / "tests" / "fixtures" / "folder_route" / "cases.json").read_text(encoding="utf-8"))
    [case] = [c for c in cases["cases"] if c["name"] == NOT_OBJECTS]
    given = json.loads(case["line"])
    values = {key: given[key] for key in ("checkpoint", "data", "system", "probe")}
    assert values == {"checkpoint": [1], "data": "x", "system": 5, "probe": [None]}
    run = "not-objects"
    records = [{**r, "run_id": run, "ts": 1000.0 + r["step"]} for r in _with_every_column(40)]
    for at, (key, value) in enumerate(values.items()):  # each alone on a row, then all four on one row
        records[10 + at][key] = value
    records[20].update(values)
    for r in records:  # something for the detectors to find: a gradient spike at step 30
        r["grad_norm"] = 50.0 if r["step"] == 30 else 1.0 + 0.01 * (r["step"] % 5)
    folder = tmp_path / "records"
    folder.mkdir()
    path = folder / f"{run}.rank0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    by_folder, by_sender = tmp_path / "store-folder", tmp_path / "store-sender"
    servers = [_Folder(tmp_path, folder, by_folder), _Listening(tmp_path, by_sender)]
    try:
        assert flight.send_file(path, servers[1].endpoint, run, 0, timeout=30.0)
        for store in (by_folder, by_sender):
            assert _wait(lambda: len(_rows(store, run)) == len(records)), store.name
    finally:
        for server in servers:
            server.stop()
    assert _rows(by_folder, run) == _rows(by_sender, run)
    want = ev.build_evidence(path)
    on_file = ev.load_records(path, all_attempts=True)
    for store in (by_folder, by_sender):
        rank = store / "runs" / run / "rank=0"
        back = ev.load_records(rank, all_attempts=True)
        assert back == on_file, store.name
        assert not any(flight.COLUMNS_NOT_READ in r for r in back)
        got = ev.build_evidence(rank)
        # A store's own words of its liveness (the server's status) aside, which a file has none of.
        status_kinds = {"job_stalled", "rank_silent"}
        assert {k: c for k, c in got["kind_checks"].items() if k not in status_kinds} == \
            {k: c for k, c in want["kind_checks"].items() if k not in status_kinds}, store.name
        assert got["incidents"] == want["incidents"] and got["incidents"], store.name
        assert [i for i in got.get("not_checked", ()) if i.get("check") not in ("liveness", "status")] == \
            want.get("not_checked", []), store.name


def test_the_judge_and_every_reader_take_a_stored_row_whose_checkpoint_text_is_not_json(tmp_path):
    pa = pytest.importorskip("pyarrow")
    fl = pytest.importorskip("pyarrow.flight")
    from _judge_harness import HAS_BINARY, JudgedServer, bearer, judged

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    store = tmp_path / "store"
    server = JudgedServer(store, 0, "--flush-steps", "10", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3")
    try:
        rows = [_row(step) for step in range(60)]
        batch = pa.RecordBatch.from_pylist(rows, schema=flight.flight_schema())
        client = fl.FlightClient(server.endpoint)
        try:
            writer, reader = client.do_put(fl.FlightDescriptor.for_path("runs", RUN, "rank=0"), batch.schema,
                                           fl.FlightCallOptions(headers=bearer(server.endpoint)))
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
    folder = store / "runs" / RUN
    report = json.loads((folder / "rank=0" / "incidents.json").read_text(encoding="utf-8"))
    assert [(i["kind"], i["step"]) for i in report["incidents"]] == [("grad_spike", 20)], report["incidents"]
    assert report["last_step"] == 59
    [entry] = [i for i in report["not_checked"] if i["check"] == "columns_not_read"]
    assert (entry["column"], entry["records"], entry["first_step"], entry["kinds"]) == (
        "checkpoint_json", 1, 30, ["resume_incomplete", "resume_lr_change"])
    assert report["kind_checks"]["resume_incomplete"]["value"] == "unavailable"
    # The store read back: the records with no checkpoint on row 30, and the entry, from the parts.
    stored = ev.load_records(folder / "rank=0", all_attempts=True)
    assert [sorted(r.get(flight.COLUMNS_NOT_READ, {})) for r in stored if r["step"] == 30] == [["checkpoint_json"]]
    from_parts = ev.build_evidence(folder / "rank=0")
    assert _entry(from_parts, "checkpoint_json") == entry
    env = {**os.environ, "PYTHONPATH": str(SDK / "src")}

    def run(*argv) -> subprocess.CompletedProcess:
        done = subprocess.run([sys.executable, "-m", "tensorquill", *argv], capture_output=True, text=True,
                              timeout=300, cwd=tmp_path, env=env)
        assert done.returncode == 0 and "Traceback" not in done.stderr, done.stdout + done.stderr
        return done

    # One read of the store (judged here), the all-ranks view (from the report), runs and compare: each says it.
    one = run(str(folder), "--rank", "0", "-o", str(tmp_path / "one.json"))
    assert "columns_not_read" in one.stdout and "Gradient spike" in one.stdout, one.stdout
    run(str(folder), "--rank", "all", "-o", str(tmp_path / "all.json"))
    every = json.loads((tmp_path / "all.json").read_text(encoding="utf-8"))
    assert every["kind_checks"]["resume_incomplete"]["value"] == "unavailable"
    assert "columns_not_read" in json.dumps(every)
    listed = run("runs", str(store), "--json")
    assert RUN in listed.stdout
    plain = tmp_path / "plain" / f"{RUN}-plain.rank0.jsonl"
    plain.parent.mkdir()
    plain.write_text("".join(json.dumps({**{k: v for k, v in _record(s).items() if v is not None},
                                         "run_id": f"{RUN}-plain"}) + "\n" for s in range(60)), encoding="utf-8")
    compared = run("compare", str(folder), str(plain))
    assert "resume_incomplete: unavailable in A; checked (1 records) in B" in compared.stdout, compared.stdout
    from tensorquill.compact import compact_evidence

    compact = compact_evidence(json.loads((tmp_path / "one.json").read_text(encoding="utf-8")))
    assert _entry(compact, "checkpoint_json")["column"] == "checkpoint_json"
    # The MCP server over the run's folder: the entry among what was not checked.
    from test_mcp_server import Client

    client = Client(folder, cwd=tmp_path, log=tmp_path / "mcp.log")
    try:
        client.initialize()
        listed = client.call("list_incidents")
        assert "columns_not_read" in json.dumps(listed)
        client.call("get_all_ranks_status")
    finally:
        client.kill()
