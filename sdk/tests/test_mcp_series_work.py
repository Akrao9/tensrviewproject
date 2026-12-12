"""The work one `get_series` call does, counted: a reply cut to fit the wire computes each column's range once,
a series that is not a router's runs no router refusal, and a second window over the same records reads them
from the series' index instead of walking every record again. Every reply is the one the call gave before the
work was taken out; the replies here are compared whole.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from tensorquill import mcp_series, mcp_server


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
