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


def _run(store: Path, run: str, variant: str, state: str = "capture_stopped", *, stopped_ranks=(1,), ranks=(0, 1),
         resumed: bool = False) -> Path:
    """`variant`: X (rank 1 stopped at step 7, a NaN on it at step 5), Y (stopped, no incident) or H (healthy).
    `stopped_ranks` are the ranks whose capture stopped (the NaN is on the highest), `ranks` the run's. `resumed`: the
    stopped ranks' status is of attempt 2, started again with nothing stored and its capture stopped before any step,
    while their report is still attempt 1's."""
    folder = store / "runs" / run
    entries = []
    for rank in ranks:
        stopped = rank in stopped_ranks and variant in ("X", "Y")
        last = 7 if stopped else 9
        attempt = folder / f"rank={rank}" / "attempt=1"
        attempt.mkdir(parents=True)
        (attempt / f"part-00000000-{last:08d}.parquet").write_bytes(b"")
        (attempt.parent / "incidents.json").write_text(json.dumps(
            _report(run, rank, last, [NAN] if stopped and variant == "X" and rank == max(stopped_ranks) else [])))
        entry = {"rank": rank, "attempt": 1, "last_step": last, "phase": "train", "state": "active", "severity": None,
                 "stream": "open"}
        if stopped:
            entry.update(state=state, capture_stopped={"reason": "sink_error", "seconds": 2, "step": 7})
            if resumed:
                entry.update(attempt=2, last_step=None, attempt_without_steps=True,
                             capture_stopped={"reason": "sink_error", "seconds": 2, "step": None})
        entries.append(entry)
    (folder / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "run_id": run, "summary": "active", "server_running": True, "refresh_seconds": 30.0,
        "written_at_ms": int(time.time() * 1000), "world_size": len(ranks), "missing_ranks": [], "ranks": entries,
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
        assert mine["read_from"]["unknown_why"] == {"1": f"capture_stopped: {STOPPED_WORDS}: nothing is judged there since"}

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


# --- Every rank stopped, one rank read, a resumed rank, and local files (the readers' other paths) ------------------


def _all_stopped_checks(text: str, view: dict, want: dict) -> None:
    assert view["run_state"]["state"] == want["state"] and view["last_step"]["max"] == 7, view["last_step"]
    assert view["judged_ranks"] == [] and view["judged_to_stop_ranks"] == view["unknown_ranks"]
    assert "the steps stored before the stop are judged through step 7" in text, text
    assert "nothing judged" not in text and "kinds checked on the steps stored before the capture stopped" in text, text


@pytest.mark.parametrize("variant", ["X", "Y"])
@pytest.mark.parametrize("ranks", [(0, 1), (0,)], ids=["both ranks stopped", "a run of one rank"])
def test_when_every_rank_stopped_its_stored_steps_are_still_judged(tmp_path, monkeypatch, capsys, variant, ranks):
    """With no rank current, the run keeps its last step (7) and what was checked on the steps stored; before, `runs`
    showed `?` for both, the all-ranks line said nothing judged yet beside a listed NaN, and compare gave no last step."""
    store = tmp_path / "store"
    run = _run(store, "stopped", variant, stopped_ranks=ranks, ranks=ranks)
    healthy = _run(store, "healthy", "H")
    want = _expected(variant)
    out = tmp_path / "all.json"
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(out))
    _all_stopped_checks(text, json.loads(out.read_text()), want)
    assert ("NaN or Inf at step 5" in text) is (variant == "X")
    row = next(r for r in json.loads(_command(monkeypatch, capsys, "runs", str(store), "--json")) if r["run_id"] == "stopped")
    assert row["last_step"] == 7 and row["kinds_checked"] is not None and row["run_state"] == want["state"], row
    assert row["incidents"] is not None and ("rank_incidents_not_known" not in row), row
    listed = _command(monkeypatch, capsys, "runs", str(store))
    line = next(entry for entry in listed.splitlines() if entry.strip().startswith("stopped"))
    assert " 7 " in line and " of 35 " in line, line  # its last step and kinds checked (the start time is not known)
    said = _command(monkeypatch, capsys, "compare", str(run), str(healthy), "-o", str(tmp_path / "c.json"))
    line = next(entry for entry in said.splitlines() if entry.startswith("  A  stopped"))
    assert f": {want['state']}, last step 7, {want['incidents']} incident" in line, line
    assert "(sink_error, after committing step 7)" in line and "stopped while training went on" in line, line
    counts = mcp_server.get_all_ranks_status(mcp_server.Source(run), {})["ranks"]
    assert (counts["judged"]["count"], counts["unknown"]["count"]) == (0, len(ranks)) and counts["capture_stopped"]


@pytest.mark.parametrize("variant", ["X", "Y"])
def test_compare_of_the_stopped_rank_alone_names_its_stop(tmp_path, monkeypatch, capsys, variant):
    """`compare --rank 1` on the stopped rank: its line names the stop with its step, and its JSON carries it."""
    store = tmp_path / "store"
    run = _run(store, "stopped", variant)
    healthy = _run(store, "healthy", "H")
    want = _expected(variant)
    result = tmp_path / "c.json"
    said = _command(monkeypatch, capsys, "compare", str(run), str(healthy), "--rank", "1", "-o", str(result))
    line = next(entry for entry in said.splitlines() if entry.startswith("  A  stopped"))
    assert f": {want['state']}," in line and f"{want['incidents']} incident" in line and f"({STOPPED_WORDS}" in line, line
    mine = json.loads(result.read_text())["runs"][0]
    assert mine["read_from"]["rank"] == 1 and mine["read_from"]["unknown_ranks"] == [1]
    _stop(mine["read_from"]["capture_stopped"])


def test_a_resumed_rank_whose_new_attempt_stopped_is_named_by_every_reader(tmp_path, monkeypatch, capsys):
    """The status (attempt 2, started again with nothing stored) records rank 1's stop while its report is still attempt
    1's: the rank is not judged (an earlier attempt's report), and every reader names the stop, not only "not judged"."""
    store = tmp_path / "store"
    run = _run(store, "stopped", "Y", resumed=True)
    healthy = _run(store, "healthy", "H")
    words = "rank 1's capture stopped while training went on (sink_error, before committing any step)"
    out = tmp_path / "all.json"
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(out))
    view = json.loads(out.read_text())
    assert (view["judged_ranks"], view["unknown_ranks"], view["capture_stopped_ranks"]) == ([0], [1], [1])
    assert "judged_to_stop_ranks" not in view and words in text, text
    assert view["run_state"]["state"] == "unknown"
    listed = _command(monkeypatch, capsys, "runs", str(store))
    assert f"stopped: 1 of its ranks have no current report (1 judged); {words}" in listed, listed
    said = _command(monkeypatch, capsys, "compare", str(run), str(healthy), "-o", str(tmp_path / "c.json"))
    line = next(entry for entry in said.splitlines() if entry.startswith("  A  stopped"))
    assert words in line, line
    counts = mcp_server.get_all_ranks_status(mcp_server.Source(run), {})["ranks"]
    assert [counts[key]["count"] for key in ("judged", "unknown", "clean")] == [1, 1, 1]
    assert counts["capture_stopped"]["said"].startswith(words)


def _local_run(folder: Path, run: str, stopped: bool) -> None:
    """Two ranks of local files, each with its evidence file written as `python -m tensorquill <file>` writes it; with
    `stopped`, rank 1's capture stopped at step 7 (its stop notice beside the file, `sink.write_stop_notice`)."""
    from tensorquill import sink

    for rank in (0, 1):
        last = 7 if stopped and rank == 1 else 9
        path = folder / f"{run}.rank{rank}.jsonl"
        path.write_text("".join(json.dumps({"schema_version": 1, "run_id": run, "rank": rank, "attempt": 1, "step": step,
                                            "ts": float(step), "grad_norm": 1.0 + (step % 3) / 100}) + "\n"
                                for step in range(last + 1)))
        if stopped and rank == 1:
            assert sink.write_stop_notice(path, run_id=run, rank=rank, attempt=1, reason="sink_error", step=7)
        ev.write_evidence(ev.build_evidence(str(path)), folder / f"{run}.rank{rank}.evidence.json")


def test_a_local_run_whose_rank_stopped_reads_the_same_in_every_reader(tmp_path, monkeypatch, capsys):
    """A run kept as local files: the stop notice beside rank 1's file is the same fact (`capture_stopped_in` reads the
    files' ends). compare called the run healthy with both ranks judged, while `runs` and the single-file reader called
    it unknown."""
    folder = tmp_path / "out"
    folder.mkdir()
    _local_run(folder, "locY", stopped=True)
    _local_run(folder, "locH", stopped=False)
    for order, label in ((("locY", "locH"), "A"), (("locH", "locY"), "B")):
        result = tmp_path / f"c-{label}.json"
        said = _command(monkeypatch, capsys, "compare", *order, "--source", str(folder), "-o", str(result))
        line = next(entry for entry in said.splitlines() if entry.startswith(f"  {label}  locY"))
        assert ": unknown," in line and "last step 9" in line and f"1 of 2 ranks ({STOPPED_WORDS}" in line, line
        other = next(entry for entry in said.splitlines() if entry.startswith(f"  {'B' if label == 'A' else 'A'}  locH"))
        assert ": healthy," in other and "all 2 ranks" in other, other
        mine = next(r for r in json.loads(result.read_text())["runs"] if r["label"] == label)
        assert mine["run_state"] == "unknown"
        _counts(mine["read_from"]["judged_ranks"], mine["read_from"]["unknown_ranks"])
        _stop(mine["read_from"]["capture_stopped"])
    listed = _command(monkeypatch, capsys, "runs", str(folder))
    assert f"locY: 1 of its ranks have no current report (1 judged); {STOPPED_WORDS}" in listed, listed
    row = next(r for r in json.loads(_command(monkeypatch, capsys, "runs", str(folder), "--json")) if r["run_id"] == "locY")
    assert row["run_state"] == "unknown" and (row["evidence"]["judged_ranks"], row["evidence"]["unknown_ranks"]) == (1, 1)
    _stop(row["evidence"]["capture_stopped"])
    healthy_row = next(r for r in json.loads(_command(monkeypatch, capsys, "runs", str(folder), "--json"))
                       if r["run_id"] == "locH")
    assert healthy_row["run_state"] == "healthy" and "capture_stopped" not in healthy_row["evidence"]
    one = _command(monkeypatch, capsys, str(folder / "locY.rank1.jsonl"), "-o", str(tmp_path / "one.json"))
    assert "Run state: unknown (capture stopped on 1 rank while training went on (rank 1: sink_error" in one, one
    answer = mcp_server.list_runs(mcp_server.Source(folder / "locY.rank0.jsonl"), {})
    row = next(r for r in answer["runs"] if r["run_id"] == "locY")
    assert row["run_state"] == "unknown" and (row["evidence"]["judged_ranks"], row["evidence"]["unknown_ranks"]) == (1, 1)
