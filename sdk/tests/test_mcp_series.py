"""The MCP `get_series` answers: a router's series through an evidence file whose records have changed, a
number too large for a float, every reply within `MAX_ANSWER_BYTES`, and the probe's head and attention
series.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tensorquill import evidence as ev
from tensorquill import mcp_server


# --------------------------------------------------------------------------------------------------
# Wave AO, lane AO-9: the MCP server's answers on BUG-25.
#
# 1. A router's series through an evidence file whose step records have changed since it was written
#    (the capture grew, or is another, shorter one) is the records' as they are now, never the
#    file's older samples, and the answer says the file's samples were not used.
# 2. A number too large for a float (an integer like 10**400, which `Session.log` takes and the
#    capture writes) is said as such in a series and raises nothing.
# 3. Every reply line, an error among them, is at most `MAX_ANSWER_BYTES` long.
#
# They need what the SDK needs.
# --------------------------------------------------------------------------------------------------


ROUTER = "r0"


def _rows(steps: range, collapse_from: int | None = None, run_id: str = "r") -> list[dict]:
    """Records of one router with two experts; from `collapse_from` on, the second gets nothing."""
    return [{"schema_version": 1, "run_id": run_id, "rank": 0, "step": step,
             "moe": {ROUTER: [20, 0] if collapse_from is not None and step >= collapse_from else [10, 10]},
             "scalars": {"loss": float(step)}} for step in steps]


def _write(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def _series(source: mcp_server.Source, **arguments) -> dict:
    return mcp_server.get_series(source, {"kind": "router", "name": ROUTER, **arguments})


# --- 1. A router's series through an older evidence file --------------------------------------


def test_a_routers_series_through_an_older_evidence_file_is_the_grown_captures(tmp_path):
    """The file judged steps 0 to 2; the capture beside it grew to step 5, and its router
    collapsed at step 3. The series is the capture's, flags and all, as starting the server on the
    capture gives it, and the answer says the file judged fewer steps than the records hold."""
    capture = _write(tmp_path / "r.jsonl", _rows(range(6), collapse_from=3))
    report = tmp_path / "r.evidence.json"
    ev.write_evidence(ev.build_evidence(_rows(range(3))), report)

    whole = _series(mcp_server.Source(capture))
    assert whole["steps"] == [0, 1, 2, 3, 4, 5] and whole["first_flagged_step"] == 3

    answer = _series(mcp_server.Source(report))
    assert answer["records"] == str(capture)
    for key in ("recorded", "steps", "values", "over_range", "first_flagged_step"):
        assert answer[key] == whole[key], key
    note = answer["evidence_file"]
    assert str(report) in note and "steps 0 to 2" in note and "steps 0 to 5" in note
    # An explicit range past the file's steps is answered, not refused.
    assert _series(mcp_server.Source(report), start=5)["steps"] == [5]


def test_a_capture_that_grows_between_two_calls_is_read_again(tmp_path):
    """One server, two calls: while the capture holds what the file judged, the file's samples
    answer; once it has grown, the records do."""
    capture = _write(tmp_path / "r.jsonl", _rows(range(3)))
    report = tmp_path / "r.evidence.json"
    ev.write_evidence(ev.build_evidence(_rows(range(3))), report)
    source = mcp_server.Source(report)

    first = _series(source)
    assert first["steps"] == [0, 1, 2] and "evidence_file" not in first

    _write(capture, _rows(range(6), collapse_from=3))
    second = _series(source)
    assert second["steps"] == [0, 1, 2, 3, 4, 5] and second["first_flagged_step"] == 3
    assert "evidence_file" in second


def test_a_shorter_capture_than_the_file_judged_is_read_as_it_is(tmp_path):
    """The capture beside the file was started again and holds fewer steps than the file judged:
    the series has the capture's steps, not the file's."""
    report = tmp_path / "r.evidence.json"
    ev.write_evidence(ev.build_evidence(_rows(range(6), collapse_from=3)), report)
    _write(tmp_path / "r.jsonl", _rows(range(3)))

    answer = _series(mcp_server.Source(report))
    assert answer["steps"] == [0, 1, 2] and "first_flagged_step" not in answer
    assert "steps 0 to 5" in answer["evidence_file"] and "steps 0 to 2" in answer["evidence_file"]


def test_the_same_steps_with_other_counts_are_not_the_files(tmp_path):
    """The capture holds the file's steps, with other counts at one of them (another run under the
    same name and rank): the counts are the capture's."""
    report = tmp_path / "r.evidence.json"
    ev.write_evidence(ev.build_evidence(_rows(range(4))), report)
    _write(tmp_path / "r.jsonl", _rows(range(4), collapse_from=3))

    answer = _series(mcp_server.Source(report))
    assert answer["values"]["largest_share"] == [0.5, 0.5, 0.5, 1.0]
    assert "evidence_file" in answer


def test_records_that_are_no_capture_give_the_records_series_without_the_files_flags(tmp_path, monkeypatch):
    """With --records naming a run folder of a store, nothing can judge the records here: the
    routing is theirs at every step, with no flags, and the answer says so."""
    capture = _write(tmp_path / "r.jsonl", _rows(range(6), collapse_from=3))
    held = mcp_server.Source(capture).rank_records(None)
    folder = tmp_path / "store" / "runs" / "r"
    folder.mkdir(parents=True)
    records, names, origin, scalar_only = held
    report = tmp_path / "elsewhere" / "r.evidence.json"
    report.parent.mkdir()
    ev.write_evidence(ev.build_evidence(_rows(range(3))), report)
    source = mcp_server.Source(report, records=folder)
    monkeypatch.setattr(source, "rank_records", lambda rank: (records, names, {**origin, "records": str(folder)}, scalar_only))

    answer = _series(source)
    assert answer["steps"] == [0, 1, 2, 3, 4, 5]
    assert answer["values"]["largest_share"] == [0.5, 0.5, 0.5, 1.0, 1.0, 1.0]
    assert "first_flagged_step" not in answer and "with no flags" in answer["evidence_file"]


def test_an_evidence_file_that_judged_these_records_answers_with_its_own_flags(tmp_path):
    """Pinned: when the records are the ones the file judged, the file's samples and flags answer,
    not a rebuild (the file may have been written with other thresholds): a flag set in the file
    by hand is in the answer."""
    _write(tmp_path / "r.jsonl", _rows(range(4)))
    document = ev.build_evidence(_rows(range(4)))
    for sample in document["samples"]:
        if sample["step"] == 1:
            sample["overloaded"] = [1]
    report = tmp_path / "r.evidence.json"
    ev.write_evidence(document, report)

    answer = _series(mcp_server.Source(report))
    assert answer["steps"] == [0, 1, 2, 3] and answer["first_flagged_step"] == 1
    assert answer["values"]["overloaded"] == [0, 1, 0, 0] and "evidence_file" not in answer


# --- 2. A number too large for a float --------------------------------------------------------

BIG = 10**400  # `Session.log` takes it and the capture writes it; float() of it raises OverflowError

SERIES_OF = [  # kind, name, the record's field holding it
    ("scalar", "x", lambda v: {"scalars": {"x": v}}),
    ("scalar", "grad_norm", lambda v: {"grad_norm": v}),
    ("layer", "blk", lambda v: {"layers": {"blk": {"abs_max": v}}}),
    ("parameter", "w", lambda v: {"grad_norms": {"w": v}}),
]


def _with(field, values: list) -> list[dict]:
    return [{"schema_version": 1, "run_id": "r", "rank": 0, "step": step, **field(value)} for step, value in enumerate(values)]


def _call(source: mcp_server.Source, name: str, arguments: dict, request_id=1) -> bytes:
    request = {"jsonrpc": "2.0", "id": request_id, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    return mcp_server.handle_line(source, json.dumps(request).encode())


@pytest.mark.parametrize("kind, name, field", SERIES_OF, ids=[f"{k}-{n}" for k, n, _ in SERIES_OF])
def test_a_series_holding_an_integer_too_large_for_a_float_is_answered(tmp_path, kind, name, field):
    """The integer is shown as recorded, left out of min, max and median, and counted apart from
    the values that are not finite: it is a finite number that no float holds."""
    capture = _write(tmp_path / "r.jsonl", _with(field, [1.0, 2.0, BIG, 4.0]))
    answer = mcp_server.get_series(mcp_server.Source(capture), {"kind": kind, "name": name})
    column = next(iter(answer["over_range"]))
    assert answer["values"][column] == [1.0, 2.0, BIG, 4.0]
    over = answer["over_range"][column]
    assert over == {"recorded": 4, "min": 1.0, "min_step": 0, "max": 4.0, "max_step": 3, "median": 2.0,
                    "first": 1.0, "last": 4.0, "too_large_for_a_float": 1, "first_too_large_step": 2}

    reply = json.loads(_call(mcp_server.Source(capture), "get_series", {"kind": kind, "name": name}))
    assert reply["result"]["isError"] is False


def test_a_series_whose_every_value_is_too_large_for_a_float_has_no_range(tmp_path):
    capture = _write(tmp_path / "r.jsonl", _with(lambda v: {"scalars": {"x": v}}, [BIG, -BIG]))
    over = mcp_server.get_series(mcp_server.Source(capture), {"kind": "scalar", "name": "x"})["over_range"]["value"]
    assert over == {"recorded": 2, "too_large_for_a_float": 2, "first_too_large_step": 0}


def test_values_that_are_not_finite_are_still_counted_as_before(tmp_path):
    """Pinned: a NaN and an Inf are `not_finite`, as before."""
    capture = _write(tmp_path / "r.jsonl", _with(lambda v: {"scalars": {"x": v}}, [1.0, "nan", "inf", 2.0]))
    over = mcp_server.get_series(mcp_server.Source(capture), {"kind": "scalar", "name": "x"})["over_range"]["value"]
    assert over["not_finite"] == 2 and over["first_not_finite_step"] == 1 and "too_large_for_a_float" not in over


def test_an_attention_series_holding_an_integer_too_large_for_a_float_is_answered(tmp_path):
    probe = lambda v: {"probe": {"attention": {"att": {"entropy_share": [v], "max_logit": [0.5]}}}}
    capture = _write(tmp_path / "r.jsonl", _with(probe, [0.5, 0.6, BIG, 0.7]))
    answer = mcp_server.get_series(mcp_server.Source(capture), {"kind": "attention", "name": "att"})
    assert answer["steps"] == [0, 1, 2, 3]


def test_a_capture_the_detectors_cannot_read_for_a_large_integer_is_said_so(tmp_path):
    """A router's series on a capture runs the detectors; where they raised on the integer, the
    answer said the detectors could not read the records, and the server reported no failure of its
    own. Since the join (lane AO-S: `evidence._finite` reads the integer as unreadable) they do not
    raise, and the series is answered."""
    rows = [{**row, "grad_norm": BIG if row["step"] == 2 else 1.0} for row in _rows(range(4))]
    capture = _write(tmp_path / "r.jsonl", rows)
    reply = json.loads(_call(mcp_server.Source(capture), "get_series", {"kind": "router", "name": ROUTER}))
    text = reply["result"]["content"][0]["text"]
    assert "failed inside the server" not in text
    assert reply["result"]["isError"] is False, text


def test_a_routers_series_on_a_capture_with_a_large_integer_is_answered(tmp_path):
    rows = [{**row, "grad_norm": BIG if row["step"] == 2 else 1.0} for row in _rows(range(4))]
    capture = _write(tmp_path / "r.jsonl", rows)
    assert _series(mcp_server.Source(capture))["steps"] == [0, 1, 2, 3]


def test_compare_runs_over_a_run_holding_an_integer_too_large_for_a_float_is_answered(tmp_path):
    for run_id, third in (("a", BIG), ("b", 3.0)):
        _write(tmp_path / f"{run_id}.jsonl", [{"schema_version": 1, "run_id": run_id, "rank": 0, "step": step,
                                               "scalars": {"loss": third if step == 2 else 1.0 + step}} for step in range(4)])
    reply = json.loads(_call(mcp_server.Source(tmp_path / "a.jsonl"), "compare_runs", {"runs": ["a", "b"]}))
    assert "failed inside the server" not in reply["result"]["content"][0]["text"]


def test_an_incidents_score_too_large_for_a_float_has_the_words_for_no_score():
    """An evidence file is read as JSON, so a score can be any integer: it is no score, not a raise."""
    assert mcp_server.score_display({"score": BIG}) == "no score"
    assert mcp_server.score_display({"score": 31}) == "score 31.0"


# --- 3. Every reply line within MAX_ANSWER_BYTES ----------------------------------------------

ROCKET = "\U0001F680"  # twelve bytes in a reply line, which escapes every character outside ASCII


def _within(line: bytes) -> dict:
    """The reply line, newline included, fits the cap; the reply, parsed."""
    assert line is not None and len(line) + 1 <= mcp_server.MAX_ANSWER_BYTES, f"a reply of {len(line)} bytes"
    return json.loads(line)


def _raw(source: mcp_server.Source, message) -> bytes:
    return mcp_server.handle_line(source, json.dumps(message).encode())


@pytest.fixture
def capture(tmp_path) -> mcp_server.Source:
    return mcp_server.Source(_write(tmp_path / "r.jsonl", _rows(range(4))))


def test_a_tools_error_naming_a_long_name_outside_ascii_is_cut_to_fit(capture):
    reply = _within(_call(capture, "get_series", {"kind": "scalar", "name": ROCKET * 4500}, request_id="x" * 5000))
    assert reply["id"] == "x" * 5000 and reply["result"]["isError"] is True
    assert reply["result"]["content"][0]["text"].endswith(" …")


def test_an_unknown_tool_with_a_long_name_is_a_protocol_error_that_fits(capture):
    reply = _within(_call(capture, "x" * 60_000, {}))
    assert reply["id"] == 1 and reply["error"]["code"] == mcp_server.INVALID_PARAMS
    assert reply["error"]["message"].startswith("Unknown tool: 'xxx")


def test_an_unknown_method_with_a_long_name_is_an_error_that_fits(capture):
    reply = _within(_raw(capture, {"jsonrpc": "2.0", "id": 7, "method": ROCKET * 5000}))
    assert reply["id"] == 7 and reply["error"]["code"] == mcp_server.METHOD_NOT_FOUND


def test_an_answer_that_cannot_be_cut_is_an_error_naming_the_ids_length(capture):
    """The tool list is about 30,000 bytes and is not cut: with an id of 25,000 bytes it cannot
    fit, and the reply, to the same id, says the id is what to shorten."""
    request_id = "i" * 25_000
    reply = _within(_raw(capture, {"jsonrpc": "2.0", "id": request_id, "method": "tools/list"}))
    assert reply["id"] == request_id and reply["error"]["code"] == mcp_server.INVALID_REQUEST
    assert "id" in reply["error"]["message"] and str(mcp_server.MAX_ANSWER_BYTES) in reply["error"]["message"]


def test_an_id_too_long_for_any_reply_is_answered_with_no_id(capture):
    reply = _within(_raw(capture, {"jsonrpc": "2.0", "id": "i" * 60_000, "method": "ping"}))
    assert reply["id"] is None and reply["error"]["code"] == mcp_server.INVALID_REQUEST


def test_a_failure_inside_a_tool_is_said_within_the_cap(capture, monkeypatch):
    def failing(source, arguments):
        raise RuntimeError(ROCKET * 3000)
    monkeypatch.setitem(mcp_server._HANDLERS, "list_incidents", failing)
    reply = _within(_call(capture, "list_incidents", {}, request_id="x" * 40_000))
    assert reply["id"] == "x" * 40_000 and reply["result"]["isError"] is True
    assert "failed inside the server (RuntimeError" in reply["result"]["content"][0]["text"]


@pytest.mark.parametrize("text", ["NaN", "Infinity", "-Infinity"])
def test_an_id_that_is_not_a_finite_number_is_refused_and_raises_nothing(capture, text):
    """JSON has no NaN, which Python's reader takes: the reply could not be written at all."""
    line = mcp_server.handle_line(capture, ('{"jsonrpc": "2.0", "id": %s, "method": "ping"}' % text).encode())
    reply = _within(line)
    assert reply["id"] is None and reply["error"]["code"] == mcp_server.INVALID_REQUEST


def test_each_answer_of_a_batch_fits_the_cap(capture):
    """The cap is per answer, as for a batch it always was: each of the batch's replies fits it."""
    batch = [{"jsonrpc": "2.0", "id": n, "method": "tools/call", "params": {"name": "get_series", "arguments": {
        "kind": "scalar", "name": ROCKET * 4500}}} for n in range(2)] + [{"jsonrpc": "2.0", "id": 9, "method": "y" * 60_000}]
    replies = json.loads(_raw(capture, batch))
    assert [reply["id"] for reply in replies] == [0, 1, 9]
    for reply in replies:
        assert len(json.dumps(reply, separators=(",", ":"))) + 1 <= mcp_server.MAX_ANSWER_BYTES


def test_an_error_that_fits_is_not_changed(capture):
    """Pinned: a tool's error is cut at 4,000 characters as before, and not further when it fits."""
    reply = _within(_call(capture, "get_series", {"kind": "scalar", "name": "a" * 5000}))
    text = reply["result"]["content"][0]["text"]
    with pytest.raises(mcp_server.ToolError) as raised:
        mcp_server.get_series(capture, {"kind": "scalar", "name": "a" * 5000})
    assert text == str(raised.value)[:4000]


def test_a_file_of_this_rank_and_run_with_no_sample_of_the_router_is_said_to_differ(tmp_path):
    """A file of the same rank and run that judged the router at no step (its samples left out,
    or written before routers were sampled): the records answer, judged by the detectors on the
    capture, and the note says what differs without saying why."""
    _write(tmp_path / "r.jsonl", _rows(range(6), collapse_from=3))
    document = ev.build_evidence(_rows(range(3)))
    document["samples"] = []
    report = tmp_path / "r.evidence.json"
    ev.write_evidence(document, report)

    answer = _series(mcp_server.Source(report))
    assert answer["steps"] == [0, 1, 2, 3, 4, 5] and answer["first_flagged_step"] == 3
    note = answer["evidence_file"]
    assert "at no step" in note and "steps 0 to 5" in note and "differ from what it judged" in note


# --------------------------------------------------------------------------------------------------
# Lane X5 (wave X): the run listing, the MCP server and the compact file, one test or more for
# each row it fixes.
#
# - CLI-14: the MCP server serves the probe's head and attention series.
#
# The records are built here, so nothing depends on another lane's test file.
# --------------------------------------------------------------------------------------------------


RUN = "lane-x5"


def rows(attempt: int, steps: range, first_ts: float, *, rank: int = 0, run: str = RUN) -> list[dict[str, Any]]:
    return [{"schema_version": 1, "run_id": run, "rank": rank, "attempt": attempt, "step": step, "ts": first_ts + at,
             "layers": {}, "grad_norm": 1.0, "grad_norms": {"w": 1.0}, "lr": [0.1]}
            for at, step in enumerate(steps)]


def write(path: Path, records: list[dict[str, Any]], *, tail: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records) + tail, encoding="utf-8")
    return path


# --- CLI-14 -----------------------------------------------------------------------------------
#
# The probe's head numbers (`probe.head`) and attention statistics (`probe.attention`) are
# served by `get_series` as kinds `head` and `attention`, read from the rank's step records as
# every other series is: the same rank and attempt handling, `max_points`, `start` and `end`.

HEAD, ATTN = "lm_head", "model.layers.0.self_attn"


def probed(attempt: int, steps: range, first_ts: float, *, rank: int = 0, scale: float = 1.0,
           every: int = 5) -> list[dict[str, Any]]:
    out = rows(attempt, steps, first_ts, rank=rank)
    for record in out:
        step = record["step"]
        if step % every:
            continue
        head = {"module": HEAD, "found_by": "output_embeddings", "positions": 64, "nonfinite_positions": 0,
                "vocab": 100, "calls": 1, "input_dtype": "bfloat16", "weight_dtype": "bfloat16",
                "norm": scale * (10.0 + step), "mean": -0.5, "log_z": 4.0, "gap": 0.01, "gap_relative": 0.001}
        if step == 15:
            head = {"module": HEAD, "found_by": "output_embeddings", "not_read": "the head was not called"}
        record["probe"] = {
            "histograms": {},
            "head": head,
            "attention": {ATTN: {"max_logit": [scale * step, 2.0, float("-inf")], "entropy": [1.0, 1.0, 1.0],
                                 "entropy_share": [0.2, 0.4, float("nan")], "masked_rows": 0, "invalid_rows": 0,
                                 "rows": 96, "query_len": 8, "key_len": 8, "map": [[0.5, 0.5], [0.5, 0.5]]}},
        }
    return out


def series(path: Path, **arguments: Any) -> dict[str, Any]:
    from tensorquill import mcp_server

    return mcp_server.get_series(mcp_server.Source(path), arguments)


def series_error(path: Path, **arguments: Any) -> str:
    from tensorquill import mcp_server

    with pytest.raises(mcp_server.ToolError) as error:
        mcp_server.get_series(mcp_server.Source(path), arguments)
    return str(error.value)


def test_cli14_the_head_series_is_served_from_the_probes_that_read_the_head(tmp_path):
    capture = write(tmp_path / "x.jsonl", probed(1, range(0, 50), 1000.0))
    answer = series(capture, name=HEAD)
    assert answer["kind"] == "head"
    # Probes at every fifth step; the one at 15 did not read the head, so it is not a point.
    assert answer["steps"] == [0, 5, 10, 20, 25, 30, 35, 40, 45]
    assert answer["values"]["norm"][:3] == [10.0, 15.0, 20.0]
    assert {"norm", "mean", "log_z", "gap", "gap_relative", "positions"} <= set(answer["values"])
    # Text fields are not series: no column counted as not finite.
    assert not {"module", "found_by", "input_dtype", "weight_dtype"} & set(answer["values"])
    assert answer["over_range"]["norm"]["max"] == 55.0 and "not_finite" not in answer["over_range"]["norm"]
    assert series(capture, name=HEAD, kind="head", stat="gap")["values"] == {"gap": [0.01] * 9}


def test_cli14_the_attention_series_is_the_numbers_the_detectors_judge(tmp_path):
    capture = write(tmp_path / "x.jsonl", probed(1, range(0, 50), 1000.0))
    answer = series(capture, name=ATTN)
    assert answer["kind"] == "attention" and len(answer["steps"]) == 10
    # The mean of the heads' finite entropy shares, the largest finite logit, the heads counted.
    assert answer["values"]["entropy_share"][0] == pytest.approx(0.3)
    assert answer["values"]["max_logit"][:3] == [2.0, 5.0, 10.0]
    assert answer["values"]["heads"] == [2] * 10
    assert "map" not in answer["values"] and "entropy" not in answer["values"]


def test_cli14_probe_series_keep_the_bounds_errors_rank_and_attempt_handling(tmp_path):
    # Thinned to max_points with the stride said, and start and end narrow the range.
    long = write(tmp_path / "long.jsonl", probed(1, range(0, 400), 1000.0, every=1))
    thinned = series(long, name=HEAD, max_points=10)
    assert thinned["points"] <= 10 and thinned["stride"] > 1 and "note" in thinned
    assert series(long, name=ATTN, start=100, end=104)["steps"] == [100, 101, 102, 103, 104]
    # A resume from step 22 rolls back attempt 1's later probes: they are not the run's.
    resumed = write(tmp_path / "resumed.jsonl", probed(1, range(0, 40), 1000.0) + probed(2, range(22, 40), 2000.0, scale=-1.0))
    answer = series(resumed, name=HEAD, stat="norm")
    assert answer["steps"] == [0, 5, 10, 20, 25, 30, 35]
    assert answer["values"]["norm"] == [10.0, 15.0, 20.0, 30.0, -35.0, -40.0, -45.0]
    # rank= reads that rank's own records.
    two = write(tmp_path / "two.jsonl", probed(1, range(0, 20), 1000.0) + probed(1, range(0, 20), 1000.0, rank=1, scale=3.0))
    assert series(two, name=HEAD, rank=1, stat="norm")["values"]["norm"][:2] == [30.0, 45.0]
    assert series(two, name=HEAD, stat="norm")["values"]["norm"][:2] == [10.0, 15.0]
    # The errors other series give.
    assert "is a head here, not a layer" in series_error(two, name=HEAD, kind="layer")
    assert "no head is named 'lm_heads'" in series_error(two, name="lm_heads", kind="head")
    assert f"{HEAD} (head)" in series_error(two, name="lm_heads", kind="head")
    assert "has no `max`" in series_error(two, name=ATTN, stat="max")
    assert "`expert` is for a router's series" in series_error(two, name=ATTN, expert=1)
    assert "rank 4 is not in the capture" in series_error(two, name=HEAD, rank=4)


def test_cli14_a_name_that_is_also_a_layer_stays_the_layer_unless_kind_says_otherwise(tmp_path):
    records = probed(1, range(0, 20), 1000.0)
    for record in records:
        record["layers"] = {ATTN: {"mean": 1.0, "std": 2.0, "abs_max": 3.0, "zero_frac": 0.0}}
    capture = write(tmp_path / "x.jsonl", records)
    layer = series(capture, name=ATTN)
    assert layer["kind"] == "layer" and len(layer["steps"]) == 20  # as before the probe kinds were served
    assert "kind='attention'" in layer["also"]
    assert series(capture, name=ATTN, kind="attention")["kind"] == "attention"


def test_cli14_a_run_folder_in_a_store_serves_the_probe_series_of_each_rank(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa

    from tensorquill.flight import records_to_batch

    run = tmp_path / "runs" / RUN
    for rank, scale in ((0, 1.0), (1, 3.0)):
        group = probed(1, range(0, 20), 1000.0, rank=rank, scale=scale)
        for record in group:  # a part's JSON columns are strict JSON: no NaN or Inf
            for stats in (record.get("probe") or {}).get("attention", {}).values():
                stats["entropy_share"], stats["max_logit"][2] = [0.2, 0.4, 0.6], 1.0
        folder = run / f"rank={rank}" / "attempt=1"
        folder.mkdir(parents=True)
        pq.write_table(pa.Table.from_batches([records_to_batch(group)]), folder / "part-00000000-00000019.parquet")
    assert series(run, name=HEAD, rank=1, stat="norm")["values"]["norm"] == [30.0, 45.0, 60.0]  # 15 was not read
    assert series(run / "rank=0", name=ATTN, stat="max_logit")["values"]["max_logit"] == [2.0, 5.0, 10.0, 15.0]


def test_cli14_an_attention_incident_points_at_the_attention_series():
    from tensorquill import mcp_server

    incident = {"kind": "attention_collapse", "step": 40, "modules": [{"module": ATTN, "value": 0.01, "baseline": 0.3}]}
    (call,) = mcp_server._look_next(incident, rank=1)
    assert call["arguments"] == {"name": ATTN, "kind": "attention", "stat": "entropy_share", "rank": 1}
    growth = {"kind": "attention_logit_growth", "step": 40, "modules": [{"module": ATTN, "value": 90.0, "baseline": 9.0}]}
    assert mcp_server._look_next(growth)[0]["arguments"] == {"name": ATTN, "kind": "attention", "stat": "max_logit"}
