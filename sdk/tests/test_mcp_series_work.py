"""The work one `get_series` call does, counted: a reply cut to fit the wire computes each column's range once,
a series that is not a router's runs no router refusal, and a second window over the same records reads them
from the series' index instead of walking every record again. Every reply is the one the call gave before the
work was taken out; the replies here are compared whole.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from tensorquill import mcp_series, mcp_server, mcp_source


def _write(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def _record(step: int) -> dict:
    return {"schema_version": 1, "run_id": "r", "rank": 0, "step": step,
            "scalars": {"loss": 50.0 if step == 37 else 1.0 + step / 1000},
            "moe": {"r0": [37, 1, 1, 1] if step % 10 == 9 else [10, 10, 10, 10]},
            "token_entropy": {"r0": {"mean": 1.2, "max_abs_logit": 3.0, "z_loss": 0.1}}}


def _counting(monkeypatch, name: str) -> Counter:
    """Counts the calls of `name` on `mcp_series`, the one module whose `get_series` reads it, by its first
    argument when that is a column name."""
    calls: Counter = Counter()
    real = getattr(mcp_series, name)

    def counted(*args, **kwargs):
        calls.update([args[1] if name == "_over_range" else name])
        return real(*args, **kwargs)

    monkeypatch.setattr(mcp_series, name, counted)
    return calls


def test_a_reply_cut_to_fit_computes_each_columns_range_once(tmp_path, monkeypatch):
    """Cut from 128 points to 8, the reply halved its points four times and computed the whole range's summary,
    median and all, five times. It computes it once a column now, and the reply is the one asked for 8 points."""
    capture = _write(tmp_path / "r.jsonl", [_record(step) for step in range(128)])
    asked = {"kind": "scalar", "name": "loss", "max_points": 128}
    direct = mcp_series.get_series(mcp_server.Source(capture), {**asked, "max_points": 8})
    calls = _counting(monkeypatch, "_over_range")
    answer = mcp_series.get_series(mcp_server.Source(capture), asked, lambda reply: reply["points"] <= 8)
    assert calls == {"value": 1}
    assert answer["points"] == 8 and answer["stride"] == 16 and 37 not in answer["steps"]
    assert answer["over_range"]["value"]["max_step"] == 37
    assert json.dumps(answer) == json.dumps(direct)


def test_a_routers_reply_cut_to_fit_says_its_routing_once(tmp_path, monkeypatch):
    """A router's reply cut to fit computes each column's range, its routing and its entropy's scoring once."""
    capture = _write(tmp_path / "r.jsonl", [_record(step) for step in range(128)])
    asked = {"kind": "router", "name": "r0", "max_points": 128}
    direct = mcp_series.get_series(mcp_server.Source(capture), {**asked, "max_points": 8})
    ranges = _counting(monkeypatch, "_over_range")
    said = _counting(monkeypatch, "_routing")
    scoring = _counting(monkeypatch, "_entropy_scoring")
    answer = mcp_series.get_series(mcp_server.Source(capture), asked, lambda reply: reply["points"] <= 8)
    assert set(ranges.values()) == {1} and "largest_share" in ranges
    assert said == {"_routing": 1} and scoring == {"_entropy_scoring": 1}
    assert answer["first_flagged_step"] == direct["first_flagged_step"]
    assert json.dumps(answer) == json.dumps(direct)


def _refused_router_records(steps: range) -> list[dict]:
    """A rank with two routers, `r1` refused at step 30 for a negative count, and a logged loss."""
    return [{"schema_version": 1, "run_id": "r", "rank": 0, "step": step, "scalars": {"loss": 1.0 + step / 1000},
             "moe": {"r0": [10, 10], "r1": [5, -3] if step == 30 else [6, 4]}} for step in steps]


def test_a_series_that_is_no_routers_runs_no_router_refusal(tmp_path, monkeypatch):
    """The judge's refusal of a router with a negative count read every record, sorted them and copied the
    refused ones, for a logged scalar too. A series that cannot be a router's (another kind asked, or a name no
    router has) no longer runs it, and its reply is the same."""
    capture = _write(tmp_path / "r.jsonl", _refused_router_records(range(60)))
    asked = [{"kind": "scalar", "name": "loss"}, {"name": "loss"}, {"name": "loss", "start": 40, "end": 50}]
    before = [json.dumps(mcp_series.get_series(mcp_server.Source(capture), arguments)) for arguments in asked]
    calls = _counting(monkeypatch, "routers_refused")
    after = [json.dumps(mcp_series.get_series(mcp_server.Source(capture), arguments)) for arguments in asked]
    assert calls == Counter()
    assert after == before


def test_a_router_refused_before_the_range_is_still_said_refused(tmp_path, monkeypatch):
    """A router's series still runs the refusal over every record, from the first step, so a range that starts
    after the refusal's step still says it: the series ends at step 29 and the reply names step 30."""
    capture = _write(tmp_path / "r.jsonl", _refused_router_records(range(60)))
    calls = _counting(monkeypatch, "routers_refused")
    answer = mcp_series.get_series(mcp_server.Source(capture), {"name": "r1", "start": 20, "end": 50})
    assert calls == {"routers_refused": 1}
    assert answer["range"] == {"start": 20, "end": 29, "steps": 10} and answer["recorded"]["last_step"] == 29
    assert answer["refused"]["step"] == 30 and "negative number" in answer["refused"]["reason"]
    other = mcp_series.get_series(mcp_server.Source(capture), {"name": "r0", "kind": "router", "start": 40})
    assert other["steps"][-1] == 59 and "refused" not in other


def _cold(path: Path, arguments: dict, **source) -> str:
    try:
        return json.dumps(mcp_series.get_series(mcp_server.Source(path, **source), arguments))
    except mcp_server.ToolError as error:
        return f"error: {error}"


def _asked(source: mcp_server.Source, arguments: dict) -> str:
    try:
        return json.dumps(mcp_series.get_series(source, arguments))
    except mcp_server.ToolError as error:
        return f"error: {error}"


def test_a_second_window_over_the_same_records_reads_the_series_index(tmp_path, monkeypatch):
    """The first query of a series walks the records once; later windows of it, until the capture changes, find
    their steps in the kept series by halving and read only the window. Each reply is the one a server started
    afresh gives, a spike between the sampled points in max and max_step."""
    capture = _write(tmp_path / "r.jsonl", [_record(step) for step in range(300)])
    source = mcp_server.Source(capture)
    walked = _counting(monkeypatch, "_rows")
    asked = [{"name": "loss"}, {"name": "loss", "start": 290}, {"name": "loss", "max_points": 7},
             {"name": "loss", "start": 30, "end": 40}, {"name": "loss", "start": 400}, {"name": "loss", "end": 0}]
    warm = [_asked(source, arguments) for arguments in asked]
    assert walked == {"_rows": 1}
    walked.clear()
    assert warm == [_cold(capture, arguments) for arguments in asked]
    spread = json.loads(warm[2])
    assert spread["stride"] > 1 and 37 not in spread["steps"] and spread["over_range"]["value"]["max_step"] == 37
    assert warm[4].startswith("error: ") and "from 0 to 299" in warm[4]


def test_a_routers_second_window_reuses_its_refusal_samples_and_routing(tmp_path, monkeypatch):
    """A router's series is read from the detectors' samples of the capture: the second window reruns neither
    the refusal, nor the samples, nor the search for the router's scoring, and a refusal before the range is
    still said."""
    capture = _write(tmp_path / "r.jsonl", _refused_router_records(range(60)))
    source = mcp_server.Source(capture)
    counts = [_counting(monkeypatch, name) for name in ("routers_refused", "_sample_rows", "_entropy_scoring")]
    asked = [{"name": "r1"}, {"name": "r1", "start": 20}, {"name": "r1", "start": 25, "end": 50, "max_points": 2},
             {"name": "r0", "kind": "router", "start": 50}, {"name": "r0", "expert": 2}]
    warm = [_asked(source, arguments) for arguments in asked]
    assert [sum(count.values()) for count in counts] == [1, 3, 2]
    assert warm == [_cold(capture, arguments) for arguments in asked]
    assert json.loads(warm[1])["refused"]["step"] == 30


def test_a_capture_that_changes_drops_its_series_index(tmp_path, monkeypatch):
    """The index lives with the records read under the capture's stamp: a capture that grows, or is written
    again as a run resumed from an earlier step, is read again and so is the series."""
    capture = _write(tmp_path / "r.jsonl", [{**_record(step), "attempt": 1} for step in range(100)])
    source = mcp_server.Source(capture)
    walked = _counting(monkeypatch, "_rows")
    first = json.loads(_asked(source, {"name": "loss", "start": 90}))
    assert first["steps"][-1] == 99 and walked == {"_rows": 1}
    resumed = [{**_record(step), "attempt": 1} for step in range(100)] + [
        {**_record(step), "attempt": 2, "scalars": {"loss": -float(step)}} for step in range(60, 150)]
    _write(capture, resumed)
    asked = [{"name": "loss", "start": 90}, {"name": "loss", "start": 50, "end": 70}, {"name": "loss", "max_points": 9}]
    warm = [_asked(source, arguments) for arguments in asked]
    assert walked == {"_rows": 2}
    assert warm == [_cold(capture, arguments) for arguments in asked]
    window = json.loads(warm[1])
    assert window["steps"] == list(range(50, 71)) and window["values"]["value"][10] == -60.0


def test_the_series_index_is_bounded(tmp_path, monkeypatch):
    """At most `SERIES_KEPT` series are kept for one rank's records, the least recently asked dropped first."""
    names = [f"s{number}" for number in range(mcp_source.SERIES_KEPT + 1)]
    capture = _write(tmp_path / "r.jsonl", [{"schema_version": 1, "run_id": "r", "rank": 0, "step": step,
                                             "scalars": {name: float(step) for name in names}} for step in range(20)])
    source = mcp_server.Source(capture)
    walked = _counting(monkeypatch, "_rows")
    for name in names:
        _asked(source, {"name": name})
    _asked(source, {"name": names[-1], "start": 5})
    assert walked == {"_rows": len(names)}
    _asked(source, {"name": names[0], "start": 5})
    assert walked == {"_rows": len(names) + 1}


def test_every_series_reply_is_the_same_cold_and_warm(tmp_path):
    """One server asked a matrix of series, in order and then backwards, answers each as a server started afresh
    on the same path does: a capture of two ranks with scalar-only records, an evidence file beside the capture
    it judged, and a compact one with the capture named."""
    records = [_record(step) for step in range(120)] + [{**_record(step), "rank": 1} for step in range(30)] + [
        {"schema_version": 1, "run_id": "r", "rank": 0, "step": 10, "seq": 1, "scalars": {"loss": 9.9, "evalx": 1.0}},
        {"schema_version": 1, "run_id": "r", "rank": 0, "step": 200, "seq": 2, "scalars": {"loss": 0.1}}]
    capture = _write(tmp_path / "r.jsonl", records)
    judged = tmp_path / "judged"
    judged.mkdir()
    beside = _write(judged / "m.jsonl", [_record(step) for step in range(120)])
    from tensorquill import compact, evidence as ev
    ev.write_evidence(ev.build_evidence(beside), judged / "m.evidence.json")
    kept = compact.write_compact(ev.build_evidence(beside), tmp_path / "c.evidence.json", window=2)
    sources = [(capture, {}), (judged / "m.evidence.json", {}), (kept, {"records": beside})]
    asked = [{"name": name, **window} for name in ("loss", "evalx", "r0", "nothing")
             for window in ({}, {"start": 100}, {"end": 5, "max_points": 2}, {"start": 30, "end": 60, "max_points": 4},
                            {"start": 150}, {"rank": 1, "start": 20})]
    for path, named in sources:
        source = mcp_server.Source(path, **named)
        cold = [_cold(path, arguments, **named) for arguments in asked]
        assert [_asked(source, arguments) for arguments in asked] == cold
        assert [_asked(source, arguments) for arguments in reversed(asked)] == cold[::-1]


def test_an_evidence_file_written_again_is_read_again_though_the_records_are_the_same(tmp_path):
    """A router's series from an evidence file's samples is kept on that file as read: the file written again
    with a flag the records do not change is the series' new basis, and the reply says the flag."""
    capture = _write(tmp_path / "r.jsonl", [_record(step) for step in range(20)])
    from tensorquill import evidence as ev
    document = ev.build_evidence(capture)
    report = tmp_path / "r.evidence.json"
    ev.write_evidence(document, report)
    source = mcp_server.Source(report)
    before = mcp_series.get_series(source, {"name": "r0", "start": 2, "end": 6})
    assert before["values"]["overloaded"][1:3] == [0, 0]
    for sample in document["samples"]:
        if sample["step"] == 3:
            sample["overloaded"] = [2]
    ev.write_evidence(document, report)
    after = mcp_series.get_series(source, {"name": "r0", "start": 2, "end": 6})
    assert after["values"]["overloaded"][1] == 1 and after["first_flagged_step"] == 3
    assert json.dumps(after) == _cold(report, {"name": "r0", "start": 2, "end": 6})
