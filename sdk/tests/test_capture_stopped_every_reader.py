"""A rank whose capture stopped, read through every reader of a run: one fact, the same numbers everywhere.

The store: two ranks, rank 1's capture stopped at step 7 (its status entry holds `capture_stopped`, with its liveness
reading `capture_stopped`, `lost`, `unresponsive` or `reconnecting`); variant X has a NaN on rank 1 at step 5,
variant Y no incident. The fact is decided in one function (`evidence.capture_stopped_in`, Dec 4, 2026): the rank is
judged on the steps it stored and its incidents count, and from the stop on it is unknown: in the run state's
`ranks_unknown` and the view's `unknown_ranks`, never judged as current, never clean, and named with its stop
(`capture_stopped`, worded by `evidence.capture_stopped_words`). Every reader is held to it: the run's command line
(`--rank all`, its text and its evidence file), the watcher's line, `runs` (text and `--json`), `compare` (text and
JSON, the run as A and as B) and the MCP tools `list_runs`, `get_all_ranks_status` and `list_incidents`. A healthy run
of two ranks reads as it did. Before, `compare` called both ranks judged and `runs` said "0 of its ranks have no
current report (2 judged)" while the run state named rank 1 under `ranks_unknown`.

The reports and the status are written by hand and no part is read, so none needs `pyarrow` or the server binary.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import mcp_server

NAN = {"kind": "non_finite", "step": 5, "layers": ["a"], "grads": []}
STOPPED_WORDS = "rank 1's capture stopped while training went on (sink_error, after committing step 7)"
STATES = ("capture_stopped", "lost", "unresponsive", "reconnecting")


def _report(run: str, rank: int, last: int, incidents: list[dict]) -> dict:
    return {"schema_version": 1, "source": "tensorquill-server", "run_id": run, "rank": rank, "attempt": 1,
            "last_step": last, "steps": last + 1, "incidents": incidents, "checked": list(ev.SERVER_KINDS),
            "kind_checks": ev.kind_checks(dict.fromkeys(ev.INPUT_NEEDS, last + 1), []),
            "thresholds": {"spike_sustain": ev.SPIKE_SUSTAIN}}


def _run(store: Path, run: str, variant: str, state: str = "capture_stopped") -> Path:
    """`variant`: X (rank 1 stopped at step 7, a NaN on it at step 5), Y (stopped, no incident) or H (healthy)."""
    folder = store / "runs" / run
    entries = []
    for rank in (0, 1):
        stopped = rank == 1 and variant in ("X", "Y")
        last = 7 if stopped else 9
        attempt = folder / f"rank={rank}" / "attempt=1"
        attempt.mkdir(parents=True)
        (attempt / f"part-00000000-{last:08d}.parquet").write_bytes(b"")
        (attempt.parent / "incidents.json").write_text(json.dumps(
            _report(run, rank, last, [NAN] if stopped and variant == "X" else [])))
        entry = {"rank": rank, "attempt": 1, "last_step": last, "phase": "train", "state": "active", "severity": None,
                 "stream": "open"}
        if stopped:
            entry.update(state=state, capture_stopped={"reason": "sink_error", "seconds": 2, "step": 7})
        entries.append(entry)
    (folder / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "run_id": run, "summary": "active", "server_running": True, "refresh_seconds": 30.0,
        "written_at_ms": int(time.time() * 1000), "world_size": 2, "missing_ranks": [], "ranks": entries,
        "pauses": {}, "recommended_silent_seconds": None, "incidents": []}))
    return folder


def _command(monkeypatch, capsys, *args: str) -> str:
    """`python -m tensorquill ...` in this process: what it printed."""
    monkeypatch.setattr(sys, "argv", ["tensorquill", *args])
    capsys.readouterr()
    ev.main()
    return capsys.readouterr().out


def _expected(variant: str) -> dict:
    return {"state": "unhealthy" if variant == "X" else "unknown", "incidents": 1 if variant == "X" else 0}


def _counts(judged, unknown, clean=None) -> None:
    """Rank 0 judged and clean, rank 1 unknown: one of each, two in all."""
    assert (list(judged), list(unknown)) == ([0], [1]), (judged, unknown)
    if clean is not None:
        assert list(clean) == [0], clean


def _stop(said: dict) -> None:
    """The stop as every JSON reader carries it: rank 1, its reason and step 7."""
    assert {str(k): v for k, v in said.items()} == {"1": {"reason": "sink_error", "step": 7}}, said


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("variant", ["X", "Y"])
def test_every_reader_says_the_same_of_a_stopped_rank(tmp_path, monkeypatch, capsys, variant, state):
    store = tmp_path / "store"
    run = _run(store, "stopped", variant, state)
    healthy = _run(store, "healthy", "H")
    want = _expected(variant)

    # The run's command line: the all-ranks view, its text and its evidence file.
    out = tmp_path / "all.json"
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(out))
    view = json.loads(out.read_text())
    assert view["run_state"]["state"] == want["state"]
    codes = [r["code"] for r in view["run_state"]["reasons"]]
    assert ("incidents" in codes) is (variant == "X") and "ranks_unknown" in codes and "capture_stopped" in codes
    assert [r["ranks"] for r in view["run_state"]["reasons"] if r["code"] == "ranks_unknown"] == [[1]]
    _counts(view["judged_ranks"], view["unknown_ranks"], view["clean_ranks"])
    assert view["capture_stopped_ranks"] == [1] and view["rank_count"] == 2
    _stop(view["capture_stopped"])
    assert [(g["kind"], g["ranks"]) for g in view["incident_groups"]] == ([("non_finite", [1])] if variant == "X" else [])
    assert "1 of 2 ranks are judged from tensorquill-server's current reports" in text and "1 is unknown" in text
    assert STOPPED_WORDS in text and "every rank's report" not in text and "is current" not in text, text
    assert ("NaN or Inf at step 5" in text) is (variant == "X")
    assert "kinds checked on the 1 judged rank of 2 (rank 1 unknown since its capture stopped, so not counted)" in text
    assert f"Run state: {want['state']}" in text

    # The watcher's line: what --watch prints at each write.
    lines: list[str] = []
    ev.watch(run, tmp_path / "watched.json", interval=0.0, polls=1, rank="all",
             on_update=lambda evidence, path: lines.append(ev.incident_summary(evidence) + "\n" + ev.run_state_line(evidence)))
    assert lines and lines[-1].split("\n")[0] == text.split("\n")[0], (lines, text)
    assert f"Run state: {want['state']}" in lines[-1]

    # `runs`, text and JSON.
    listed = _command(monkeypatch, capsys, "runs", str(store))
    row_line = next(line for line in listed.splitlines() if line.strip().startswith("stopped"))
    assert want["state"] in row_line.split(), row_line
    note = next(line for line in listed.splitlines() if line.startswith("stopped: 1 of its ranks"))
    assert note.startswith("stopped: 1 of its ranks have no current report (1 judged); " + STOPPED_WORDS), note
    rows = json.loads(_command(monkeypatch, capsys, "runs", str(store), "--json"))
    row = next(r for r in rows if r["run_id"] == "stopped")
    assert row["run_state"] == want["state"] and row["evidence"]["state"] == "ranks_unknown"
    assert (row["evidence"]["judged_ranks"], row["evidence"]["unknown_ranks"]) == (1, 1)
    _stop(row["evidence"]["capture_stopped"])

    # `compare`, the stopped run as A and as B: text and JSON.
    for order, label in (((run, healthy), "A"), ((healthy, run), "B")):
        result = tmp_path / f"compare-{label}.json"
        said = _command(monkeypatch, capsys, "compare", str(order[0]), str(order[1]), "-o", str(result))
        line = next(entry for entry in said.splitlines() if entry.startswith(f"  {label}  stopped"))
        assert f": {want['state']}," in line and f"{want['incidents']} incident" in line, line
        assert f"1 of 2 ranks ({STOPPED_WORDS}" in line, line
        other = next(entry for entry in said.splitlines() if entry.startswith(f"  {'B' if label == 'A' else 'A'}  healthy"))
        assert ": healthy," in other and "all 2 ranks" in other, other
        assert "incidents on other ranks were not compared" not in said, said
        found = json.loads(result.read_text())
        mine = next(r for r in found["runs"] if r["label"] == label)
        assert mine["run_state"] == want["state"] and mine["incidents"] == want["incidents"]
        _counts(mine["read_from"]["judged_ranks"], mine["read_from"]["unknown_ranks"])
        _stop(mine["read_from"]["capture_stopped"])
        # Its current report stands: its parts are not judged again here.
        assert "judged_here" not in mine["read_from"]
        assert mine["read_from"]["unknown_why"] == {"1": f"capture_stopped: {STOPPED_WORDS}: its incidents on the steps"
                                                         " it stored are listed, and nothing is judged there since"}

    # The MCP tools.
    runs_answer = mcp_server.list_runs(mcp_server.Source(run), {})  # the runs beside the run folder
    row = next(r for r in runs_answer["runs"] if r["run_id"] == "stopped")
    assert row["run_state"] == want["state"] and (row["evidence"]["judged_ranks"], row["evidence"]["unknown_ranks"]) == (1, 1)
    _stop(row["evidence"]["capture_stopped"])
    status = mcp_server.get_all_ranks_status(mcp_server.Source(run), {})
    incidents = mcp_server.list_incidents(mcp_server.Source(run), {})
    for answer in (status, incidents):
        assert answer["run_state"]["state"] == want["state"]
        counts = answer["ranks"]
        assert [counts[key]["count"] for key in ("judged", "unknown", "clean")] == [1, 1, 1], counts
        assert counts["judged"]["count"] + counts["unknown"]["count"] == counts["count"] == 2
        assert counts["capture_stopped"]["ranks"] == "1" and counts["capture_stopped"]["said"].startswith(STOPPED_WORDS)
    assert incidents["incident_count"] == want["incidents"]
    assert [item["rank"] for item in status["per_rank"] if item["judged"]] == [0]
    one = mcp_server.list_incidents(mcp_server.Source(run), {"rank": 1})
    assert one["rank"]["note"].startswith(STOPPED_WORDS) and one["incident_count"] == want["incidents"]


def test_a_healthy_run_of_two_ranks_reads_as_before(tmp_path, monkeypatch, capsys):
    store = tmp_path / "store"
    run = _run(store, "healthy", "H")
    other = _run(store, "other", "H")
    out = tmp_path / "all.json"
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(out))
    view = json.loads(out.read_text())
    assert text.startswith("No incidents detected on any of the 2 ranks: every rank's report from tensorquill-server is"
                           " current through step 9."), text
    assert "kinds checked on both ranks" in text, text
    assert (view["judged_ranks"], view["unknown_ranks"], view["clean_ranks"]) == ([0, 1], [], [0, 1])
    assert "capture_stopped_ranks" not in view and "capture_stopped" not in view and view["run_state"]["state"] == "healthy"
    listed = _command(monkeypatch, capsys, "runs", str(store))
    assert "no current report" not in listed and "capture stopped" not in listed
    row = next(r for r in json.loads(_command(monkeypatch, capsys, "runs", str(store), "--json")) if r["run_id"] == "healthy")
    assert row["run_state"] == "healthy" and row["evidence"]["state"] == "current" and "capture_stopped" not in row["evidence"]
    assert (row["evidence"]["judged_ranks"], row["evidence"]["unknown_ranks"]) == (2, 0)
    said = _command(monkeypatch, capsys, "compare", str(run), str(other), "-o", str(tmp_path / "compare.json"))
    assert "healthy, last step 9, 0 incidents; all 2 ranks from" in said, said
    counts = mcp_server.get_all_ranks_status(mcp_server.Source(run), {})["ranks"]
    assert [counts[key]["count"] for key in ("judged", "unknown", "clean")] == [2, 0, 2] and "capture_stopped" not in counts
