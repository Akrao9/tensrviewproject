"""An input that holds several run IDs, through every reader: `first_divergence` answers `no_answer` with
`several_run_ids`, the listing shows the file in that state, `compare` names it, and the evidence, the
command line, the Rust detectors and the MCP series refuse records of two runs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

import tensorquill
from tensorquill import divergence as dv
from tensorquill import evidence as ev
from tensorquill import mcp_server
from tensorquill import runs as runs_module


# --------------------------------------------------------------------------------------------------
# Lane AE8: the readers' side of WAVE_AE_CONTRACT.md, sections 5 and 6.
#
# Section 5, an input that holds several run IDs. `first_divergence` checks each input on its own,
# over every row of the rank, and answers `no_answer` with `several_run_ids` for an input that is not
# one run; `runs` and the MCP `list_runs` list a file whose rank holds several run IDs as one row in
# the state `several_run_ids`, with no run state, last step or incident, whatever evidence file lies
# beside it; `compare` names that file and its IDs when a run is not found. The author's test: a file
# whose first and last rows say `r1` and whose middle says `r2`, through every reader, small (the last
# megabyte, parsed) and over a megabyte (the scan of the part before it, in the sink's key order and
# in another).
# --------------------------------------------------------------------------------------------------


CASES = json.loads((Path(__file__).parent / "fixtures" / "wave_ae" / "cases.json").read_text())["cases"]
SECTION_5 = [(name, body) for name, body in CASES.items() if body["section"] == 5]


def record(run: str | None, step: int, *, sink_order: bool = True, gn: float = 1.0) -> dict[str, Any]:
    """A step record. In the sink's order the four keys the scan reads lead the line
    (`runs._RECORD_HEAD`); otherwise `step` comes first and the line is parsed whole."""
    head: dict[str, Any] = {"schema_version": 1, **({"run_id": run} if run is not None else {}), "rank": 0, "attempt": 0}
    body = {"step": step, "ts": 1000.0 + step, "grad_norm": gn, "lr": [0.1],
            "layers": {"blk": {"mean": 0.0, "std": 1.0, "abs_max": 1.0, "zero_frac": 0.0}}, "grad_norms": {"w": gn + step}}
    return {**head, **body} if sink_order else {**body, **head}


def write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def call(where: Path, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    reply = mcp_server.call_tool(mcp_server.Source(where), 1, {"name": name, "arguments": arguments or {}})
    assert reply["result"]["isError"] is False, reply
    return json.loads(reply["result"]["content"][0]["text"])


def refused(where: Path, name: str, arguments: dict[str, Any] | None = None) -> str:
    reply = mcp_server.call_tool(mcp_server.Source(where), 1, {"name": name, "arguments": arguments or {}})
    assert reply["result"]["isError"] is True, reply
    return reply["result"]["content"][0]["text"]


# --- Section 5: first_divergence ------------------------------------------------------------------


@pytest.mark.parametrize("name,body", SECTION_5, ids=[name for name, _ in SECTION_5])
def test_each_case_of_section_5_gives_its_expected(name, body):
    """Fails before for the three new cases: the rows of two run IDs were read as one run."""
    result = dv.first_divergence(body["given"]["records_a"], body["given"]["records_b"])
    expected = body["expected"]
    assert result["answer"] == expected["answer"]
    assert result.get("several_run_ids") == expected["several_run_ids"]
    if expected["several_run_ids"] is None:
        assert "several_run_ids" not in result  # the key only when its condition holds
    else:
        for side, ids in expected["several_run_ids"].items():
            assert f"run {side.upper()}'s rows of rank 0 hold {len(ids)} run IDs" in result["reason"]
            assert ", ".join(repr(run) for run in ids) in result["reason"]
        assert len(expected["several_run_ids"]) == result["reason"].count("run IDs (")


def test_a_row_with_no_run_id_beside_named_rows_is_another_run():
    clean = [record("r1", s) for s in range(40)]
    mixed = [record("r1", s) for s in range(20)] + [record(None, s) for s in range(20, 39)] + [record("r1", 39)]
    result = dv.first_divergence(clean, mixed)
    assert result["answer"] == "no_answer" and result["several_run_ids"] == {"b": [None, "r1"]}
    assert "(no run_id, 'r1')" in result["reason"]
    # Rows that all name none are one run, as `check_one_run` reads them.
    assert "several_run_ids" not in dv.first_divergence(clean, [record(None, s) for s in range(40)])


def test_each_input_is_checked_over_every_row_of_the_chosen_rank_only():
    """A row of another rank, of another run ID, is not read for rank 0."""
    a = [record("r1", s) for s in range(40)]
    b = [record("r2", s) for s in range(40)] + [{**record("r9", 5), "rank": 1}]
    assert dv.first_divergence(a, b)["answer"] == "no_divergence"
    assert dv.first_divergence(a, b, rank=1)["answer"] == "no_answer"  # A has no rank 1: as before
    mixed = [record("r1", s) for s in range(40)] + [{**record("r9", 5), "rank": 1}, {**record("r8", 6), "rank": 1}]
    assert dv.first_divergence(mixed, [{**r, "rank": 1} for r in a], rank=1)["several_run_ids"] == {"a": ["r8", "r9"]}


def test_a_row_replaced_by_a_later_attempt_still_counts_for_the_check():
    """The check is over every row of the rank, before attempts are resolved."""
    # The earlier attempt is 0 and the later 1: an attempt of -1 is refused since wave AF (section 1).
    b = [{**record("r2", s), "attempt": 1} for s in range(40)] + [record("r9", 10)]
    assert dv.first_divergence([record("r1", s) for s in range(40)], b)["several_run_ids"] == {"b": ["r2", "r9"]}


# --- Section 5: the author's test through every reader ------------------------------------------

KINDS = ["small", "large_sink_order", "large_other_order"]


def mixed_rows(kind: str) -> list[dict[str, Any]]:
    """`r1` at the first and last rows and `r2` only in the middle. Over a megabyte, `r2` is only in
    the part before the last megabyte, so only the scan of that part can see it."""
    if kind == "small":
        return [record("r1", s) for s in range(15)] + [record("r2", s) for s in range(15, 30)] + \
               [record("r1", s) for s in range(30, 45)]
    order = kind == "large_sink_order"
    rows = [record("r1", s, sink_order=order) for s in range(300)]
    rows += [record("r2", s, sink_order=order) for s in range(300, 400)]
    rows += [record("r1", s, sink_order=order) for s in range(400, 11000)]
    return rows


@pytest.fixture(params=KINDS)
def mixed(request, tmp_path: Path) -> dict[str, Any]:
    folder = tmp_path / "out"
    folder.mkdir()
    rows = mixed_rows(request.param)
    path = write(folder / "r1.rank0.jsonl", rows)
    assert rows[0]["run_id"] == rows[-1]["run_id"] == "r1" and {r["run_id"] for r in rows} == {"r1", "r2"}
    if request.param != "small":
        size = path.stat().st_size
        assert size > 2 * runs_module._TAIL_BYTES
        with path.open("rb") as file:  # the last megabyte holds no r2 line
            file.seek(size - runs_module._TAIL_BYTES)
            assert b'"r2"' not in file.read()
    # An evidence file of r1's rows alone, written after the records: it is not read.
    evidence_path = path.with_suffix(".evidence.json")
    ev.write_evidence(ev.build_evidence([r for r in rows if r["run_id"] == "r1"], detectors="python"), evidence_path)
    later = path.stat().st_mtime + 5
    os.utime(evidence_path, (later, later))
    write(folder / "other.rank0.jsonl", [record("other", s) for s in range(45)])
    return {"kind": request.param, "folder": folder, "path": path, "rows": rows}


def test_runs_lists_the_file_as_several_run_ids_with_no_state_and_no_incident(mixed):
    """Fails before: the row was r1's, `current` and as healthy as its evidence file said."""
    rows = {row["run_id"]: row for row in runs_module.list_runs(mixed["folder"])}
    row = rows["r1"]
    assert row["evidence"]["state"] == "several_run_ids"
    assert row["evidence"]["run_ids"] == ["r1", "r2"]
    assert row["evidence"]["files"] == [{"path": str(mixed["path"]), "ranks": [0], "run_ids": ["r1", "r2"]}]
    assert row["run_state"] is None and row["incidents"] is None and row["first_incident"] is None
    assert row["kinds_checked"] is None and row["last_step"] is None and "freshness" not in row
    assert "path" not in row["evidence"]  # the evidence file beside it was not read
    text = runs_module.listing_text(list(rows.values()), mixed["folder"])
    assert "r1.rank0.jsonl holds, for rank 0, the records of more than one run (r1, r2)" in text
    assert rows["other"]["evidence"]["state"] == "missing"  # a file of one run ID is listed as before


def test_mcp_list_runs_carries_the_state_and_the_ids(mixed):
    listed = {row["run_id"]: row for row in call(mixed["path"], "list_runs")["runs"]}
    assert listed["r1"]["evidence"]["state"] == "several_run_ids" and listed["r1"]["evidence"]["run_ids"] == ["r1", "r2"]
    assert listed["r1"]["run_state"] is None and listed["r1"]["incidents"] is None


def test_compare_names_the_file_that_holds_a_run_not_found(mixed):
    """Fails before: "no run r2", and nothing said r2 was in r1's file."""
    with pytest.raises(runs_module.RunLookupError) as raised:
        tensorquill.compare_runs("r2", "other", source=mixed["folder"], paths=False)
    message = str(raised.value)
    assert "no run with the ID or name 'r2'" in message
    assert "r1.rank0.jsonl holds, for rank 0, the records of runs r1, r2" in message
    text = refused(mixed["path"], "compare_runs", {"runs": ["r2", "other"]})
    assert "r1.rank0.jsonl holds, for rank 0, the records of runs r1, r2" in text
    # The run the file is named for is refused by the detectors, as before.
    with pytest.raises(ValueError, match="more than one run"):
        tensorquill.compare_runs("r1", "other", source=mixed["folder"], paths=False)


def test_first_divergence_on_the_file_has_no_answer(mixed):
    """Fails before: the mixed rows were compared as one run."""
    other = [record("other", s) for s in range(len(mixed["rows"]))]
    result = dv.first_divergence(mixed["rows"], other)
    assert result["answer"] == "no_answer" and result["several_run_ids"] == {"a": ["r1", "r2"]}
    loaded = ev.load_records(str(mixed["path"]))
    assert dv.first_divergence(other, loaded)["several_run_ids"] == {"b": ["r1", "r2"]}


def test_the_readers_that_refused_already_still_refuse(mixed):
    """Passes on the base too: `get_series`, `list_incidents` and `build_evidence` read every row."""
    assert "more than one run" in refused(mixed["path"], "get_series", {"name": "w", "kind": "parameter"})
    assert "more than one run" in refused(mixed["path"], "list_incidents")
    with pytest.raises(ValueError, match="more than one run"):
        ev.build_evidence(str(mixed["path"]), detectors="python")


def test_a_split_rank_whose_restart_file_holds_another_run_in_the_middle(tmp_path):
    """A rank in two files, the second of a name of its own, read whole (`_rank_across_files`),
    not scanned: its run IDs are read there."""
    folder = tmp_path / "out"
    folder.mkdir()
    write(folder / "r1.rank0.jsonl", [record("r1", s) for s in range(20)])
    restart = [{**r, "attempt": 1} for r in [record("r1", s) for s in range(15, 25)] + [record("r2", s) for s in range(25, 30)]
               + [record("r1", s) for s in range(30, 40)]]
    write(folder / "restart.jsonl", restart)
    (row,) = runs_module.list_runs(folder)
    assert row["evidence"]["state"] == "several_run_ids"
    assert row["evidence"]["files"] == [{"path": str(folder / "restart.jsonl"), "ranks": [0], "run_ids": ["r1", "r2"]}]
    assert row["run_state"] is None and row["last_step"] is None


def test_one_rank_each_of_its_own_run_id_in_one_file_is_listed_as_before(tmp_path):
    """The page's condition is a rank that holds more than one run ID; this file's ranks hold one each."""
    folder = tmp_path / "out"
    folder.mkdir()
    write(folder / "mixed.jsonl", [record("r1", s) for s in range(10)] + [{**record("r2", s), "rank": 1} for s in range(10)])
    (row,) = runs_module.list_runs(folder)
    assert row["evidence"]["state"] != "several_run_ids"


def test_a_run_that_is_found_reads_nothing_more(tmp_path, monkeypatch):
    """The file scan for the IDs runs only for a run not found."""
    folder = tmp_path / "out"
    folder.mkdir()
    write(folder / "a.rank0.jsonl", [record("a", s) for s in range(45)])
    write(folder / "b.rank0.jsonl", [record("b", s) for s in range(45)])
    looked: list[str] = []
    monkeypatch.setattr(runs_module, "files_holding_run", lambda source, wanted: looked.append(wanted) or [])
    tensorquill.compare_runs("a", "b", source=folder, paths=False)
    assert looked == []
    with pytest.raises(runs_module.RunLookupError, match="no run with the ID or name 'c'"):
        tensorquill.compare_runs("a", "c", source=folder, paths=False)
    assert looked == ["c"]


# --------------------------------------------------------------------------------------------------
# Lane U7 (Nov 19, 2026): the readers of `evidence.py`, `evidence_system.py`, `mcp_server.py`
# and `trigger.py` where the audit of the code found no report, a wrong report, or a report an
# agent cannot parse. Each test failed on `main` at 1767a4a and passes with the lane's fix.
#
# Only the tests marked with `RUST` need the server binary (`TENSORQUILL_SERVER_BIN`); the
# others run without it. Nothing here sends to a webhook or starts any command but a shell
# `printf` into a file in the test's own temporary folder.
# --------------------------------------------------------------------------------------------------


_BINARY = os.environ.get("TENSORQUILL_SERVER_BIN")
RUST = pytest.mark.skipif(
    not (_BINARY and Path(_BINARY).is_file()), reason="needs the server binary: set TENSORQUILL_SERVER_BIN"
)


def _capture(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


# --- 3. One run's evidence never shows another run's records -------------------------------------


TWO_RUNS = [{"run_id": "X", "rank": 0, "step": 0, "grad_norm": 1.0},
            {"run_id": "Y", "rank": 0, "step": 1, "grad_norm": float("nan")}]


@pytest.mark.parametrize("rows", [
    TWO_RUNS,
    # A row with no run ID beside a named run's: of no named run, so not of X's stream either.
    [TWO_RUNS[0], {"rank": 0, "step": 1, "grad_norm": float("nan")}],
], ids=["two runs", "a named run and a row with none"])
def test_records_of_two_runs_are_refused_before_any_rule_runs(tmp_path, rows):
    # On main: evidence for X, showing Y's non_finite gradient at step 1.
    with pytest.raises(ValueError, match="more than one run"):
        tensorquill.build_evidence(rows)
    # Two jobs appending to one custom-named file: the same refusal from the file.
    shared = _capture(tmp_path / "shared.jsonl", [{**r, "grad_norm": "nan"} if r["step"] else r for r in rows])
    with pytest.raises(ValueError, match="more than one run"):
        tensorquill.build_evidence(shared)


def test_the_command_line_refuses_a_file_of_two_runs_with_a_usage_error(tmp_path, monkeypatch, capsys):
    # As the Rust detectors' refusal reaches the user (parser.error), not as a traceback.
    shared = _capture(tmp_path / "shared.jsonl", [{**r, "grad_norm": "nan"} if r["step"] else r for r in TWO_RUNS])
    monkeypatch.setattr("sys.argv", ["tensorquill", str(shared), "--detectors", "python", "-o", str(tmp_path / "o.json")])
    with pytest.raises(SystemExit) as stopped:
        ev.main()
    assert stopped.value.code == 2 and "more than one run" in capsys.readouterr().err
    assert not (tmp_path / "o.json").exists()


@RUST
def test_the_rust_detectors_refuse_the_same_rows():
    # The Rust side's own refusal (detect.rs `detect_rows`), unchanged here: both engines refuse.
    with pytest.raises(ValueError, match="more than one run"):
        tensorquill.build_evidence(TWO_RUNS, detectors="rust", server_binary=_BINARY)
    from tensorquill.server_detect import server_report

    with pytest.raises(RuntimeError, match="send one rank of one run"):
        server_report(TWO_RUNS, binary=_BINARY)


def test_a_later_attempt_of_another_run_does_not_roll_this_one_back():
    x = [{"run_id": "X", "rank": 0, "attempt": 1, "step": s, "grad_norm": 1.0} for s in range(5)]
    y = [{"run_id": "Y", "rank": 0, "attempt": 2, "step": s, "grad_norm": 1.0} for s in range(2)]
    assert len(ev.resolve_attempts(x + y)) == 7  # main: 2, X's steps 0 to 4 cut by Y's start at 0
    # Within one run a resume still replaces what it rolled back.
    again = [{**r, "run_id": "X"} for r in y]
    assert [(r["attempt"], r["step"]) for r in ev.resolve_attempts(x + again)] == [(2, 0), (2, 1)]


def test_rows_with_no_run_id_still_make_one_stream():
    # Files written before run_id existed: every row has none, and they are read as before.
    old = [{"rank": 0, "step": 0, "grad_norm": 1.0}, {"rank": 0, "step": 1, "grad_norm": float("nan")}]
    evidence = tensorquill.build_evidence(old)
    assert evidence["run_id"] is None and [(i["kind"], i["step"]) for i in evidence["incidents"]] == [("non_finite", 1)]


# --------------------------------------------------------------------------------------------------
# Lane AD5 (wave AD): the readers and the MCP tools.
#
# 5. One records file that holds two run IDs: `get_series` mixed their rows into one series; it now
#    refuses them, as `list_incidents` does on the same file.
# --------------------------------------------------------------------------------------------------


def write_capture(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def plain_rows(run: str = "r1", steps: range = range(30), rank: int = 0, **extra: Any) -> list[dict[str, Any]]:
    return [{"schema_version": 1, "run_id": run, "rank": rank, "attempt": 1, "step": s, "ts": 1000.0 + s,
             "grad_norm": 1.0, "grad_norms": {"w": 1.0 + s / 100}, **extra} for s in steps]


def evidence_beside(capture: Path, evidence: dict[str, Any]) -> Path:
    return ev.write_evidence(evidence, capture.with_suffix(".evidence.json"))


# --- 5. One records file that holds two run IDs ---------------------------------------------------


def test_a_series_of_a_file_with_two_run_ids_is_refused_as_its_incidents_are(tmp_path):
    rows = plain_rows("r1", range(51)) + plain_rows("r2", range(40))
    capture = write_capture(tmp_path / "r1.rank0.jsonl", rows)
    said = refused(capture, "get_series", {"name": "w", "kind": "parameter"})
    assert "more than one run ('r1', 'r2')" in said and "cannot give a series" in said
    assert "more than one run ('r1', 'r2')" in refused(capture, "list_incidents")
    # An evidence file of r1 beside the mixed records: its series is read from them, and refused too.
    evidence_beside(capture, ev.build_evidence(plain_rows("r1", range(51))))
    beside = capture.with_suffix(".evidence.json")
    assert "more than one run ('r1', 'r2')" in refused(beside, "get_series", {"name": "w", "kind": "parameter"})
    # One run's file: the series as before, one point a step.
    one = write_capture(tmp_path / "solo" / "r3.rank0.jsonl", plain_rows("r3", range(51)))
    series = call(one, "get_series", {"name": "w", "kind": "parameter", "max_points": 1000})
    steps = series["steps"]
    assert steps == sorted(set(steps)) and len(steps) == 51
