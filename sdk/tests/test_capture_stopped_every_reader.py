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
    first = text.splitlines()[0]
    assert "stored steps through step 7 were judged" in first or "through step 7, " in first, first
    assert "kinds read from step records checked" in first, first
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
    assert " 7 " in line and " of 39 " in line, line  # its last step and kinds checked (the start time is not known)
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


# --- One rank of a local run, stop notices with bad fields, ranks with no evidence file, and what was judged -------


def _local_files(folder: Path, run: str, ranks, stopped_ranks, *, evidence: bool = True, notice=None) -> None:
    """Local files of `ranks`, each with steps 0-9, or 0-7 for a stopped rank, whose stop notice beside its file is
    `sink.write_stop_notice`'s, or `notice` written as is (a notice with bad fields); with `evidence`, each rank's
    evidence file as `python -m tensorquill <file>` writes it."""
    from tensorquill import sink

    for rank in ranks:
        stopped = rank in stopped_ranks
        last = 7 if stopped else 9
        path = folder / f"{run}.rank{rank}.jsonl"
        path.write_text("".join(json.dumps({"schema_version": 1, "run_id": run, "rank": rank, "attempt": 1, "step": step,
                                            "ts": float(step), "grad_norm": 1.0 + (step % 3) / 100}) + "\n"
                                for step in range(last + 1)))
        if stopped and notice is None:
            assert sink.write_stop_notice(path, run_id=run, rank=rank, attempt=1, reason="sink_error", step=7)
        elif stopped:
            sink.stop_notice_path(path).write_text(json.dumps({
                "marker": sink.STOP_MARKER, "version": 1, "run_id": run, "rank": rank, "attempt": 1,
                "records_bytes": path.stat().st_size, **notice}))
        if evidence:
            ev.write_evidence(ev.build_evidence(str(path)), folder / f"{run}.rank{rank}.evidence.json")


def test_one_rank_of_a_local_run_read_alone_reads_its_stop(tmp_path, monkeypatch, capsys):
    """`compare --rank 1` of a local run whose rank 1 stopped, and compare of a one-rank local run whose only rank
    stopped, read the rank's end as the single-file reader does: unknown, the stop named (before: healthy)."""
    folder = tmp_path / "out"
    folder.mkdir()
    _local_files(folder, "locY", (0, 1), (1,))
    _local_files(folder, "locH", (0, 1), ())
    _local_files(folder, "solo", (0,), (0,))
    _local_files(folder, "soloH", (0,), ())
    for args, run, rank in ((("locY", "locH", "--rank", "1"), "locY", 1), (("solo", "soloH"), "solo", 0)):
        result = tmp_path / f"c-{run}.json"
        said = _command(monkeypatch, capsys, "compare", *args, "--source", str(folder), "-o", str(result))
        line = next(entry for entry in said.splitlines() if entry.startswith(f"  A  {run}"))
        assert ": unknown, last step 7, 0 incidents" in line, line
        assert f"rank {rank}'s capture stopped while training went on (sink_error, after committing step 7)" in line, line
        mine = json.loads(result.read_text())["runs"][0]
        assert mine["run_state"] == "unknown" and mine["read_from"]["unknown_ranks"] == [rank]
        assert mine["read_from"]["capture_stopped"] == {str(rank): {"reason": "sink_error", "step": 7}}
        other = next(entry for entry in said.splitlines() if entry.startswith("  B  "))
        assert ": healthy," in other, other


BAD_NOTICES = {
    "a negative step": ({"reason": "sink_error", "step": -3}, "sink_error"),
    "a step that is text": ({"reason": "sink_error", "step": "7"}, "sink_error"),
    "a reason that is a number": ({"reason": 5, "step": "x"}, "unknown"),
    "an empty reason": ({"reason": "", "step": -1}, "unknown"),
    "no step key": ({"reason": "sink_error"}, "sink_error"),
}


@pytest.mark.parametrize("notice, reason", list(BAD_NOTICES.values()), ids=list(BAD_NOTICES))
def test_a_stop_notice_with_bad_fields_says_its_step_is_not_readable(tmp_path, monkeypatch, capsys, notice, reason):
    """A readable notice whose step is not one reads unknown and says the step is not readable from the notice, with
    the file's last stored step (before: "before committing any step" over a file holding steps 0 to 7)."""
    folder = tmp_path / "out"
    folder.mkdir()
    _local_files(folder, "bad", (0, 1), (1,), notice=notice)
    _local_files(folder, "locH", (0, 1), ())
    words = f"rank 1's capture stopped while training went on ({reason}, its step not readable from the stop notice;" \
            " the file's last stored step is 7)"
    one = _command(monkeypatch, capsys, str(folder / "bad.rank1.jsonl"), "-o", str(tmp_path / "one.json"))
    assert "Run state: unknown" in one and "before any step" not in one and "before committing" not in one, one
    for line in ("Run end:", "Run state:"):  # each line that words the stop
        said = next(entry for entry in one.splitlines() if entry.startswith(line))
        assert "its step not readable from the stop notice; the file's last stored step is 7" in said, said
    listed = _command(monkeypatch, capsys, "runs", str(folder))
    assert words in listed and "before committing any step" not in listed, listed
    row = next(r for r in json.loads(_command(monkeypatch, capsys, "runs", str(folder), "--json")) if r["run_id"] == "bad")
    assert row["evidence"]["capture_stopped"] == {"1": {"reason": reason, "step_not_read": True, "last_stored_step": 7}}
    said = _command(monkeypatch, capsys, "compare", "bad", "locH", "--source", str(folder), "-o", str(tmp_path / "c.json"))
    assert words in said and "before committing any step" not in said, said


def test_a_stop_reason_is_capped_where_it_is_printed_and_returned(tmp_path, monkeypatch, capsys):
    """The writer caps a reason at 40 characters, and so does the server; a notice holding 100,000 is read capped."""
    folder = tmp_path / "out"
    folder.mkdir()
    _local_files(folder, "long", (0, 1), (1,), notice={"reason": "r" * 100_000, "step": 7})
    _local_files(folder, "locH", (0, 1), ())
    capped = "r" * 40
    one = _command(monkeypatch, capsys, str(folder / "long.rank1.jsonl"), "-o", str(tmp_path / "one.json"))
    listed = _command(monkeypatch, capsys, "runs", str(folder))
    said = _command(monkeypatch, capsys, "compare", "long", "locH", "--source", str(folder), "-o", str(tmp_path / "c.json"))
    for text in (one, listed, said):
        assert capped in text and "r" * 41 not in text, len(text)
    row = next(r for r in json.loads(_command(monkeypatch, capsys, "runs", str(folder), "--json")) if r["run_id"] == "long")
    assert row["evidence"]["capture_stopped"]["1"]["reason"] == capped and row["end"]["capture_stopped"]["1"]["reason"] == capped
    assert json.loads((tmp_path / "c.json").read_text())["runs"][0]["read_from"]["capture_stopped"]["1"]["reason"] == capped
    # A status that holds a longer one (a server that did not cap it) is read capped too.
    store = tmp_path / "store"
    run = _run(store, "stopped", "Y")
    status = json.loads((run / "watchdog.json").read_text())
    status["ranks"][1]["capture_stopped"]["reason"] = "r" * 100_000
    (run / "watchdog.json").write_text(json.dumps(status))
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(tmp_path / "all.json"))
    view = json.loads((tmp_path / "all.json").read_text())
    assert capped in text and "r" * 41 not in text and view["capture_stopped"]["1"]["reason"] == capped
    assert "r" * 41 not in json.dumps(view["run_state"])


def test_a_stopped_rank_with_no_evidence_file_is_named_from_its_notice(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "out"
    folder.mkdir()
    _local_files(folder, "noev", (0, 1), (1,), evidence=False)
    row = next(r for r in json.loads(_command(monkeypatch, capsys, "runs", str(folder), "--json")) if r["run_id"] == "noev")
    _stop(row["evidence"]["capture_stopped"])
    answer = mcp_server.list_runs(mcp_server.Source(folder / "noev.rank0.jsonl"), {})
    _stop(next(r for r in answer["runs"] if r["run_id"] == "noev")["evidence"]["capture_stopped"])


def test_a_local_run_whose_every_rank_stopped_keeps_its_last_step_and_kinds(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "out"
    folder.mkdir()
    _local_files(folder, "allstop", (0, 1), (0, 1))
    _local_files(folder, "locH", (0, 1), ())
    row = next(r for r in json.loads(_command(monkeypatch, capsys, "runs", str(folder), "--json")) if r["run_id"] == "allstop")
    assert row["last_step"] == 7 and row["kinds_checked"] is not None and row["incidents"] is not None, row
    assert row["run_state"] == "unknown" and (row["evidence"]["judged_ranks"], row["evidence"]["unknown_ranks"]) == (0, 2)
    said = _command(monkeypatch, capsys, "compare", "allstop", "locH", "--source", str(folder), "-o", str(tmp_path / "c.json"))
    line = next(entry for entry in said.splitlines() if entry.startswith("  A  allstop"))
    assert ": unknown, last step 7, 0 incidents; 0 of 2 ranks" in line and "were judged" in line, line
    mine = json.loads((tmp_path / "c.json").read_text())["runs"][0]
    assert mine["last_step"] == 7 and {n: (v["through_step"], v["incidents"]) for n, v in
                                       mine["read_from"]["judged_to_stop"].items()} == {"0": (7, 0), "1": (7, 0)}


@pytest.mark.parametrize("variant", ["X", "Y"])
def test_what_was_judged_of_a_stopped_rank_s_stored_steps_is_said(tmp_path, monkeypatch, capsys, variant):
    """A stopped rank's stored steps were judged: every reader says through which step and with how many incidents,
    where "nothing is said about incidents on them" said less than is true."""
    store = tmp_path / "store"
    run = _run(store, "stopped", variant)
    healthy = _run(store, "healthy", "H")
    out = tmp_path / "all.json"
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(out))
    view = json.loads(out.read_text())
    found = view["judged_to_stop"]["1"]
    kinds = len(ev.KIND_INPUTS)
    assert (found["through_step"], found["incidents"], found["kinds"]) == (7, 1 if variant == "X" else 0, kinds), found
    assert 0 < found["kinds_checked"] <= kinds, found  # the rank's own kinds checked, from its report
    judged = (f"rank 1's stored steps through step 7 were judged, {found['kinds_checked']} of the {kinds} kinds read from"
              f" step records checked: {'1 incident' if variant == 'X' else 'no incident'}")
    assert judged in text.splitlines()[0], text
    reason = next(r for r in view["run_state"]["reasons"] if r["code"] == "ranks_unknown")
    assert judged in reason["detail"] and "nothing is said about incidents on them" not in reason["detail"], reason
    assert judged in _command(monkeypatch, capsys, "runs", str(store))
    said = _command(monkeypatch, capsys, "compare", str(run), str(healthy), "-o", str(tmp_path / "c.json"))
    assert judged in next(entry for entry in said.splitlines() if entry.startswith("  A  stopped")), said
    assert mcp_server.get_all_ranks_status(mcp_server.Source(run), {})["ranks"]["capture_stopped"]["judged"] == judged


def test_a_resumed_rank_says_nothing_of_steps_its_new_attempt_did_not_store(tmp_path, monkeypatch, capsys):
    """The resumed rank's report is its earlier attempt's, which is not counted: nothing says its stored steps were
    judged."""
    store = tmp_path / "store"
    run = _run(store, "stopped", "X", resumed=True)
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(tmp_path / "all.json"))
    view = json.loads((tmp_path / "all.json").read_text())
    assert "judged_to_stop" not in view and "stored steps" not in text and "were judged:" not in text, text


# --- What was checked of a stopped rank, the compared rank, scalar rows, and an evidence file older than its stop ------


def _all_unavailable(run: Path, rank: int, kinds) -> None:
    """Rank `rank`'s report with `kinds` (of the kinds read from step records) unavailable."""
    path = run / f"rank={rank}" / "incidents.json"
    report = json.loads(path.read_text())
    report["kind_checks"] = ev.kind_checks(dict.fromkeys(ev.INPUT_NEEDS, 8), [
        {"check": "probe", "kinds": list(kinds), "reason": "the probe failed at every step"}])
    path.write_text(json.dumps(report))


@pytest.mark.parametrize("unavailable", ["every kind", "some kinds"])
def test_what_was_checked_of_a_stopped_rank_is_said_with_its_count(tmp_path, monkeypatch, capsys, unavailable):
    """With every kind on the stopped rank unavailable its words never say "no incident": "nothing could be checked";
    with some, the number checked."""
    store = tmp_path / "store"
    run = _run(store, "stopped", "Y")
    healthy = _run(store, "healthy", "H")
    record_kinds = list(ev.KIND_INPUTS)
    _all_unavailable(run, 1, record_kinds if unavailable == "every kind" else record_kinds[:5])
    words = ("rank 1's stored steps through step 7: nothing could be checked" if unavailable == "every kind" else
             f"rank 1's stored steps through step 7 were judged, {len(record_kinds) - 5} of the {len(record_kinds)} kinds"
             " read from step records checked: no incident")
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(tmp_path / "all.json"))
    view = json.loads((tmp_path / "all.json").read_text())
    reason = next(r for r in view["run_state"]["reasons"] if r["code"] == "ranks_unknown")
    listed = _command(monkeypatch, capsys, "runs", str(store))
    said = _command(monkeypatch, capsys, "compare", str(run), str(healthy), "-o", str(tmp_path / "c.json"))
    counts = mcp_server.get_all_ranks_status(mcp_server.Source(run), {})["ranks"]["capture_stopped"]["judged"]
    for found in (text.splitlines()[0], reason["detail"], listed, said, counts):
        assert words in found, found
        if unavailable == "every kind":
            assert "no incident" not in found.split("rank 1's stored steps")[1].split(";")[0], found


@pytest.mark.parametrize("where", ["local", "store"])
def test_the_compared_rank_is_never_listed_as_not_compared(tmp_path, monkeypatch, capsys, where):
    """`compare --rank 1` of a run whose rank 1 stopped with a NaN on it compares that rank's NaN, and lists only the
    other ranks as not compared; a run of one rank lists none of its own."""
    if where == "local":
        folder = tmp_path / "out"
        folder.mkdir()
        _local_files(folder, "nanstop", (0, 1), (1,))
        path = folder / "nanstop.rank1.jsonl"
        lines = path.read_text().splitlines()
        nan = json.loads(lines[5])
        nan["grad_norm"] = float("nan")
        lines[5] = json.dumps(nan)
        path.write_text("\n".join(lines) + "\n")
        from tensorquill import sink

        assert sink.write_stop_notice(path, run_id="nanstop", rank=1, attempt=1, reason="sink_error", step=7)
        _local_files(folder, "locH", (0, 1), ())
        _local_files(folder, "solo", (0,), (0,))
        _local_files(folder, "soloH", (0,), ())
        args = [("nanstop", "locH", "--rank", "1", "--source", str(folder)), ("solo", "soloH", "--source", str(folder))]
    else:
        store = tmp_path / "store"
        run = _run(store, "stopped", "X")
        healthy = _run(store, "healthy", "H")
        args = [(str(run), str(healthy), "--rank", "1")]
    for given in args:
        said = _command(monkeypatch, capsys, "compare", *given, "-o", str(tmp_path / "c.json"))
        if given[0] in ("nanstop", str(tmp_path / "store" / "runs" / "stopped")):
            assert "A only: non_finite" in said, said
            other = next(line for line in said.splitlines() if "incidents on other ranks were not compared" in line)
            assert "A ranks 0;" in other and "A ranks 0, 1" not in other, other
        else:
            assert "incidents on other ranks were not compared" not in said, said


def test_a_scalar_row_after_the_last_step_is_not_the_last_stored_step(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "out"
    folder.mkdir()
    _local_files(folder, "bad", (0, 1), (1,), notice={"reason": "sink_error", "step": -3}, evidence=False)
    from tensorquill import sink

    path = folder / "bad.rank1.jsonl"
    with path.open("a") as file:
        file.write(json.dumps({"schema_version": 2, "record": "scalars", "run_id": "bad", "rank": 1, "attempt": 1,
                               "step": 5000, "seq": 0, "scalars": {"loss": 1.0}}) + "\n")
    notice = json.loads(sink.stop_notice_path(path).read_text())
    notice["records_bytes"] = path.stat().st_size
    sink.stop_notice_path(path).write_text(json.dumps(notice))
    assert sink.read_end_marker(path)["last_stored_step"] == 7


def test_the_mcp_status_caps_a_stop_reason_in_each_rank_s_entry(tmp_path):
    store = tmp_path / "store"
    run = _run(store, "stopped", "Y")
    status = json.loads((run / "watchdog.json").read_text())
    status["ranks"][1]["capture_stopped"]["reason"] = "r" * 100_000
    (run / "watchdog.json").write_text(json.dumps(status))
    answer = mcp_server.get_all_ranks_status(mcp_server.Source(run), {})
    assert [item["capture_stopped"]["reason"] for item in answer["per_rank"] if "capture_stopped" in item] == ["r" * 40]
    assert "r" * 41 not in json.dumps(answer)


@pytest.mark.parametrize("ranks", [(0, 1), (0,)], ids=["two ranks", "one rank"])
def test_an_evidence_file_older_than_its_rank_s_stop_notice_reads_the_stop(tmp_path, monkeypatch, capsys, ranks):
    """The evidence file was written before the stop notice: runs reads the file's end as it is now, as compare does."""
    from tensorquill import sink

    folder = tmp_path / "out"
    folder.mkdir()
    _local_files(folder, "pre", ranks, ())
    _local_files(folder, "locH", ranks, ())
    last = max(ranks)
    assert sink.write_stop_notice(folder / f"pre.rank{last}.jsonl", run_id="pre", rank=last, attempt=1, reason="sink_error",
                                  step=9)
    row = next(r for r in json.loads(_command(monkeypatch, capsys, "runs", str(folder), "--json")) if r["run_id"] == "pre")
    assert row["run_state"] == "unknown", row
    said = _command(monkeypatch, capsys, "compare", "pre", "locH", "--source", str(folder), "-o", str(tmp_path / "c.json"))
    assert json.loads((tmp_path / "c.json").read_text())["runs"][0]["run_state"] == "unknown", said
    if len(ranks) > 1:
        assert (row["evidence"]["judged_ranks"], row["evidence"]["unknown_ranks"]) == (1, 1)


def test_every_rank_stopped_with_one_report_behind_says_each_rank_s_own_step(tmp_path, monkeypatch, capsys):
    """Rank 0's report covers steps through 5 of the 7 it stored: it is not judged up to its stop, and the line says
    through which step each rank judged up to its stop was judged, never 7 for rank 0."""
    store = tmp_path / "store"
    run = _run(store, "stopped", "Y", stopped_ranks=(0, 1))
    path = run / "rank=0" / "incidents.json"
    report = json.loads(path.read_text())
    report.update(last_step=5, steps=6)
    path.write_text(json.dumps(report))
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(tmp_path / "all.json"))
    first = text.splitlines()[0]
    assert "rank 1's stored steps through step 7 were judged" in first and "nothing is said about incidents on rank 0" \
        in first and "the stored steps of ranks 0" not in first, first


# --- A notice with no step key, what was checked not stated, and a step row whose seq is null -------------------------


def _without_kind_checks(run: Path, rank: int) -> None:
    path = run / f"rank={rank}" / "incidents.json"
    report = json.loads(path.read_text())
    del report["kind_checks"]
    path.write_text(json.dumps(report))


@pytest.mark.parametrize("variant", ["X", "Y"])
def test_a_stopped_rank_whose_report_does_not_say_what_was_checked_never_reads_no_incident(tmp_path, monkeypatch, capsys,
                                                                                          variant):
    """Its report has no kind_checks: the words say the incidents found, if any, and that what was checked is not
    stated, never "no incident" (before: "what was checked not stated: no incident")."""
    store = tmp_path / "store"
    run = _run(store, "stopped", variant)
    healthy = _run(store, "healthy", "H")
    _without_kind_checks(run, 1)
    words = ("rank 1's stored steps through step 7 were judged, "
             + ("1 incident found, what was checked not stated" if variant == "X" else "what was checked not stated"))
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(tmp_path / "all.json"))
    listed = _command(monkeypatch, capsys, "runs", str(store))
    said = _command(monkeypatch, capsys, "compare", str(run), str(healthy), "-o", str(tmp_path / "c.json"))
    counts = mcp_server.get_all_ranks_status(mcp_server.Source(run), {})["ranks"]["capture_stopped"]["judged"]
    for found in (text.splitlines()[0], listed, said, counts):
        assert words in found, found
        assert "no incident" not in found.split("rank 1's stored steps")[1].split(";")[0], found


def test_the_words_for_ranks_judged_to_their_stop_without_kinds_never_say_no_incident():
    """The same of several ranks, and of a rank whose count of incidents is not given."""
    words = ev.judged_to_stop_words({"1": {"through_step": 7, "incidents": 0}, "2": {"through_step": 5, "incidents": 2},
                                     "3": {"through_step": 4}})
    assert words == ("the stored steps of ranks 1 (through step 7, what was checked not stated); 2 (through step 5, "
                     "2 incidents found, what was checked not stated); 3 (through step 4, what was checked not stated) "
                     "were judged"), words


@pytest.mark.parametrize("extra", [{"seq": None}, {"seq": 5}, {"record": "scalars"}],
                         ids=["a null seq", "a seq of 5", "record scalars"])
def test_a_step_record_with_a_seq_or_record_key_is_the_last_stored_step(tmp_path, extra):
    """A record of schema version 1 carrying `"seq"` (null or a number) or `"record": "scalars"` is a step, as every
    reader takes it (`identity.is_scalar_record`: a scalar-only record is version 2): the stop notice's last stored step
    is its step, not the one before (before: any record with a `seq` key or `"record": "scalars"` was passed over)."""
    folder = tmp_path / "out"
    folder.mkdir()
    _local_files(folder, "bad", (0, 1), (1,), notice={"reason": "sink_error", "step": -3}, evidence=False)
    from tensorquill import sink

    path = folder / "bad.rank1.jsonl"
    with path.open("a") as file:
        file.write(json.dumps({"schema_version": 1, "run_id": "bad", "rank": 1, "attempt": 1, "step": 8, **extra,
                               "ts": 8.0, "grad_norm": 1.0}) + "\n")
    notice = json.loads(sink.stop_notice_path(path).read_text())
    notice["records_bytes"] = path.stat().st_size
    sink.stop_notice_path(path).write_text(json.dumps(notice))
    assert sink.read_end_marker(path)["last_stored_step"] == 8


def test_a_stop_notice_with_a_null_step_over_a_file_with_no_step_still_says_before_any_step(tmp_path):
    """The writer writes `"step": null` when no step was committed: that is still read as before any step."""
    from tensorquill import sink

    path = tmp_path / "early.rank0.jsonl"
    path.write_text("")
    assert sink.write_stop_notice(path, run_id="early", rank=0, attempt=1, reason="sink_error", step=None)
    end = sink.read_end_marker(path)
    assert end["step"] is None and "step_not_read" not in end, end
    assert ev.capture_stopped_words({0: ev.capture_stopped_in(None, None, {0: end})[0]}) == (
        "rank 0's capture stopped while training went on (sink_error, before committing any step): nothing is judged "
        "there since")


def _whole_block(status: dict) -> dict:
    """The judge's `replica.whole_norms` for this store's ranks: `w` sharded over ranks 0 and 1 (3 and 4, whole 5),
    rank 0 through step 9 and rank 1 through step 7, made with the stops the status gives."""
    label = {"v": 1, "launch": "e" * 32}
    held = {}
    for rank, last, local, value in ((0, 9, 8, 3.0), (1, 7, 4, 4.0)):
        held[rank] = ev.RankSlices(rank)
        held[rank].feed([{"run_id": "stopped", "rank": rank, "attempt": 1, "step": step, "grad_norms": {"w": value},
                          "grad_norm": value, **({"slices": {**label, "params": {"w": {"local": local, "whole": 12,
                                                                                         "ranks": [0, 1]}}}}
                                                 if step == 0 else {})} for step in range(last + 1)])
    return ev.newest_whole(held, stops=ev.stops_from_status(status), ended=ev.ended_from_status(status))


@pytest.mark.parametrize("state", STATES)
def test_every_reader_of_the_whole_norms_names_the_stopped_rank_and_shows_no_value_made_without_it(
        tmp_path, monkeypatch, capsys, state):
    """The whole values are the judge's (`replica.whole_norms` in the status) and the view opens no part: through rank 1's
    stop (after step 7) the newest step both ranks wrote is combined, and from step 8 on the value is not checked with
    rank 1 named and why, in the view's file, its printed lines and MCP's all-ranks status. No reader adds the entry
    to the run's not_checked: the run state reads as it does without the block."""
    store = tmp_path / "store"
    run = _run(store, "stopped", "Y", state)
    before = json.loads(json.dumps(ev.all_ranks_evidence(run)["run_state"]))
    status_path = run / "watchdog.json"
    status = json.loads(status_path.read_text())
    status["replica"] = {"v": 1, "tolerance": 1e-6, "steps": [], "replica_drift": [], "whole_norms": _whole_block(status)}
    status_path.write_text(json.dumps(status))

    out = tmp_path / "all.json"
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(out))
    view = json.loads(out.read_text())
    block = view["whole_norms"]
    assert block["groups"][0]["step"] == 7 and block["groups"][0]["params"]["w"]["grad_norm"]["whole"] == 5.0
    gaps = [(e["why"], e["ranks"], e["from_step"]) for e in block["not_checked"]]
    assert gaps == [("capture_stopped", [1], 8)], block["not_checked"]
    assert "whole_norms" not in {item.get("check") for item in view.get("not_checked") or ()}
    assert view["run_state"]["state"] == before["state"]
    assert [r["code"] for r in view["run_state"]["reasons"]] == [r["code"] for r in before["reasons"]]
    assert "Whole norms (ranks 0, 1, slices combined): step 7, whole gradient norm 5" in text, text
    assert ("Whole norms not checked at step 9 (rank 1): rank 1's capture stopped before step 8, so from that step on"
            " the slices it holds are missing") in text, text
    answer = mcp_server.get_all_ranks_status(mcp_server.Source(run), {})
    assert answer["whole_norms"] == block


def test_the_all_ranks_view_of_a_records_folder_names_the_stopped_rank_as_every_reader_does(tmp_path, monkeypatch, capsys):
    """The all-ranks view of a folder of records files every rank writes to (each rank judged here from its records)
    reads rank 1's stop notice as the other readers do: rank 0 judged and clean, rank 1 unknown and named with its
    stop, in the view's file, its printed lines and MCP's all-ranks status; the whole values through step 7 are
    combined and from step 8 on are not checked, with rank 1 named."""
    from tensorquill import sink

    folder = tmp_path / "out"
    folder.mkdir()
    label = {"v": 1, "launch": "e" * 32}
    for rank, last, local, value in ((0, 9, 8, 3.0), (1, 7, 4, 4.0)):
        (folder / f"stopped.rank{rank}.jsonl").write_text("".join(json.dumps({
            "schema_version": 1, "run_id": "stopped", "rank": rank, "attempt": 1, "step": step, "ts": float(step),
            "grad_norms": {"w": value}, "grad_norm": value,
            **({"slices": {**label, "params": {"w": {"local": local, "whole": 12, "ranks": [0, 1]}}}} if step == 0 else {}),
        }) + "\n" for step in range(last + 1)))
    assert sink.write_stop_notice(folder / "stopped.rank1.jsonl", run_id="stopped", rank=1, attempt=1,
                                  reason="sink_error", step=7)
    out = tmp_path / "all.json"
    text = _command(monkeypatch, capsys, str(folder), "--rank", "all", "-o", str(out))
    view = json.loads(out.read_text())
    _counts(view["judged_ranks"], view["unknown_ranks"], view["clean_ranks"])
    _stop(view["capture_stopped"])
    assert view["run_state"]["state"] == "unknown" and STOPPED_WORDS in text, text
    block = view["whole_norms"]
    assert block["groups"][0]["step"] == 7 and block["groups"][0]["params"]["w"]["grad_norm"]["whole"] == 5.0
    assert [(e["why"], e["ranks"], e["from_step"]) for e in block["not_checked"]] == [("capture_stopped", [1], 8)]
    answer = mcp_server.get_all_ranks_status(mcp_server.Source(folder), {})
    assert answer["whole_norms"] == block and answer["run_state"]["state"] == "unknown"
