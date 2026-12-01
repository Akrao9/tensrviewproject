"""What the readers say of a rank whose report is missing, by what the run's status says of the ranks with no current
report. Three cases: a server with the judge's intake on (under `python -m tensorquill serve`) whose judge has not
reported on the rank yet (the server's `JUDGE_PENDING` sentence); a server started on its own (`NO_JUDGE`); and an
older server's status, started with `--no-detect`. Under `serve` the readers say the judge is running and has not
reported on this rank yet, and do not send the user to start what is already running; the other two keep the
sentence that names `python -m tensorquill serve`. A server that has stopped, or whose status is too old for it to
be still writing it (killed), says that instead, and nothing about a running judge: held on real stores under
`serve`, with the case not reported yet beside them. The all-ranks view reads the status once, whatever the number of
ranks. Held through `read_server_report`, the all-ranks view in Python
and on the command line (`--rank all`), `runs` (text and `--json`) and the MCP server's `get_all_ranks_status`.
The server's sentences are read from server/src/watchdog.rs (`test_evidence_all_ranks_view.SENTENCES`).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import pytest

from tensorquill import evidence as ev

from test_evidence_all_ranks_view import SENTENCES

SDK = Path(__file__).resolve().parents[1]
CASES = {
    "under serve, not reported yet": (SENTENCES["protocol 6, a judge attached"], ev.MISSING_JUDGE_PENDING),
    "a server on its own": (SENTENCES["protocol 6, no judge attached"], ev.MISSING_NO_JUDGE),
    "an older server with --no-detect": (" (this server runs with --no-detect)", ev.MISSING_NO_JUDGE),
}


def _store(tmp_path: Path, words: str) -> Path:
    """A run of one rank with a stored part and no report, and a status that says `words` of its unknown ranks."""
    store = tmp_path / "store"
    folder = store / "runs" / "r" / "rank=0"
    (folder / "attempt=1").mkdir(parents=True)
    (folder / "attempt=1" / "part-00000000-00000009.parquet").write_bytes(b"")
    status = {"schema_version": 1, "run_id": "r", "summary": "active", "written_at_ms": 0, "world_size": 1,
              "ranks": [{"rank": 0, "state": "active", "attempt": 1, "last_step": 9}],
              "run_state": {"state": "unknown", "reasons": [
                  {"state": "unknown", "code": "ranks_unknown", "ranks": [0],
                   "detail": f"1 rank without a current report from this server{words}: nothing is said about"
                             " incidents on them"}]}}
    (store / "runs" / "r" / "watchdog.json").write_text(json.dumps(status), encoding="utf-8")
    return store


def _run(*argv, cwd: Path) -> str:
    done = subprocess.run([sys.executable, "-m", "tensorquill", *argv], capture_output=True, text=True, timeout=300,
                          cwd=cwd, env={**os.environ, "PYTHONPATH": str(SDK / "src")})
    assert done.returncode == 0 and "Traceback" not in done.stderr, done.stdout + done.stderr
    return done.stdout


def test_the_two_sentences_are_apart():
    assert "python -m tensorquill serve" in ev.MISSING_NO_JUDGE and "python -m tensorquill serve" not in ev.MISSING_JUDGE_PENDING
    assert "is running" in ev.MISSING_JUDGE_PENDING


@pytest.mark.parametrize("case", list(CASES))
def test_read_server_report_and_the_all_ranks_view(tmp_path, case):
    words, said = CASES[case]
    store = _store(tmp_path, words)
    look = ev.read_server_report(store / "runs" / "r" / "rank=0")
    assert (look["state"], look["reason"]) == ("missing", said)
    view = ev.all_ranks_evidence(store / "runs" / "r")
    [entry] = view["ranks"]
    assert entry["detection"]["reason"] == said


@pytest.mark.parametrize("case", list(CASES))
def test_the_command_line_all_ranks_view(tmp_path, case):
    words, said = CASES[case]
    store = _store(tmp_path, words)
    out = _run(str(store / "runs" / "r"), "--rank", "all", "-o", str(tmp_path / "all.json"), cwd=tmp_path)
    assert f"rank 0 (missing): {said}" in out, out
    other = ev.MISSING_NO_JUDGE if said == ev.MISSING_JUDGE_PENDING else ev.MISSING_JUDGE_PENDING
    assert other not in out


@pytest.mark.parametrize("case", list(CASES))
def test_runs(tmp_path, case):
    words, said = CASES[case]
    store = _store(tmp_path, words)
    for out in (_run("runs", str(store), cwd=tmp_path), _run("runs", str(store), "--json", cwd=tmp_path)):
        assert "1 of its ranks have no current report" in out or '"r"' in out, out
        if said == ev.MISSING_JUDGE_PENDING:
            assert ev.MISSING_NO_JUDGE not in out and "python -m tensorquill serve runs the judge" not in out


@pytest.mark.parametrize("case", list(CASES))
def test_the_mcp_server_s_all_ranks_status(tmp_path, case):
    words, said = CASES[case]
    store = _store(tmp_path, words)
    from test_mcp_server import Client

    client = Client(store / "runs" / "r", cwd=tmp_path, log=tmp_path / "mcp.log")
    try:
        client.initialize()
        answer = json.dumps(client.call("get_all_ranks_status"))
    finally:
        client.kill()
    assert said in answer, answer[:2000]
    other = ev.MISSING_NO_JUDGE if said == ev.MISSING_JUDGE_PENDING else ev.MISSING_JUDGE_PENDING
    assert other not in answer


# --- the status read once per view -------------------------------------------------------------------------------


def _many(tmp_path: Path, ranks: int) -> Path:
    """A run of `ranks` ranks, each with a stored part and no report, under a fresh status of a server under serve."""
    run = tmp_path / f"store-{ranks}" / "runs" / "r"
    for rank in range(ranks):
        (run / f"rank={rank}" / "attempt=1").mkdir(parents=True)
        (run / f"rank={rank}" / "attempt=1" / "part-00000000-00000009.parquet").write_bytes(b"")
    status = {"schema_version": 1, "run_id": "r", "summary": "active", "written_at_ms": 0, "world_size": ranks,
              "ranks": [{"rank": n, "state": "active", "attempt": 1, "last_step": 9} for n in range(ranks)],
              "run_state": {"state": "unknown", "reasons": [
                  {"state": "unknown", "code": "ranks_unknown", "ranks": list(range(ranks)),
                   "detail": f"{ranks} ranks without a current report from this server"
                             f"{SENTENCES['protocol 6, a judge attached']}: nothing is said about incidents on them"}]}}
    (run / "watchdog.json").write_text(json.dumps(status), encoding="utf-8")
    return run


@pytest.mark.parametrize("ranks", [8, 64, 512])
def test_the_all_ranks_view_reads_the_status_once_whatever_the_ranks(tmp_path, monkeypatch, ranks):
    """Before Nov 30, 2026 each rank with no report read and parsed the status again (512 ranks: 3.0 s, where the
    view took 41 ms before the reason was read from it)."""
    run = _many(tmp_path, ranks)
    reads = []
    real = ev.read_watchdog

    def counted(source):
        if not isinstance(source, Mapping):
            reads.append(str(source))
        return real(source)

    monkeypatch.setattr(ev, "read_watchdog", counted)
    view = ev.all_ranks_evidence(run)
    assert [entry["detection"]["reason"] for entry in view["ranks"]] == [ev.MISSING_JUDGE_PENDING] * ranks
    assert len(reads) == 1, reads[:5]
    # One rank read on its own reads the status beside it, once.
    reads.clear()
    assert ev.read_server_report(run / "rank=3")["reason"] == ev.MISSING_JUDGE_PENDING and len(reads) == 1


# --- a real server under serve: not reported yet, stopped, killed -----------------------------------------------


def _readers(run: Path, tmp_path: Path) -> dict[str, str]:
    """What each reader says of rank 0 with no report: read_server_report, the all-ranks view, and on the command
    line the all-ranks view and runs."""
    look = ev.read_server_report(run / "rank=0")
    assert look["state"] == "missing", look
    [entry] = [e for e in ev.all_ranks_evidence(run)["ranks"] if e["rank"] == 0]
    line = _run(str(run), "--rank", "all", "-o", str(tmp_path / "all.json"), cwd=tmp_path)
    listed = _run("runs", str(run.parent.parent), "--json", cwd=tmp_path)
    return {"read_server_report": look["reason"], "all_ranks_evidence": entry["detection"]["reason"],
            "--rank all": line, "runs --json": listed}


def _not_reported(tmp_path: Path, name: str):
    """`python -m tensorquill serve` whose judge looks once at its start and then not for an hour, given rows of
    rank 0 after that look over a stream left open, as a training job's is: its status says the judge has not yet
    reported on the rank. Returns the server, the run's folder and the open stream's client."""
    pa = pytest.importorskip("pyarrow")
    fl = pytest.importorskip("pyarrow.flight", reason="pyarrow is not installed")
    from _judge_harness import HAS_BINARY, JudgedServer

    from tensorquill import flight

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    store = tmp_path / name
    server = JudgedServer(store, 0, "--flush-steps", "5", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3",
                          interval=3600)
    rows = [flight.record_to_row({"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": s,
                                  "ts": float(s), "grad_norm": 1.0}) for s in range(10)]
    batch = pa.RecordBatch.from_pylist(rows, schema=flight.flight_schema())
    client = fl.FlightClient(server.endpoint)
    writer, reader = client.do_put(fl.FlightDescriptor.for_path("runs", "r", "rank=0"), batch.schema)
    writer.write_with_metadata(batch, pa.py_buffer(json.dumps(
        {"schema_version": 2, "run_id": "r", "rank": 0, "min_step": 0, "max_step": 9, "end_byte_offset": 100}).encode()))
    reader.read()  # the acknowledgement; the stream stays open
    run = store / "runs" / "r"
    deadline = time.monotonic() + 60
    while ev.read_server_report(run / "rank=0")["reason"] != ev.MISSING_JUDGE_PENDING:
        assert time.monotonic() < deadline, ev.read_server_report(run / "rank=0")
        time.sleep(0.1)
    return server, run, client


def _says(said: dict[str, str], sentence: str) -> None:
    for reader, words in said.items():
        if reader == "runs --json":
            continue
        assert sentence in words, (reader, words[:600])
    for reader, words in said.items():
        assert "is running and has not reported" not in words or sentence == ev.MISSING_JUDGE_PENDING, (reader, words)


def test_a_server_under_serve_not_reported_yet_then_stopped(tmp_path):
    server, run, client = _not_reported(tmp_path, "stopped")
    try:
        _says(_readers(run, tmp_path), ev.MISSING_JUDGE_PENDING)
    finally:
        assert server.terminate() == 0
        client.close()
    assert not (run / "rank=0" / "incidents.json").exists()
    # The server's last write leaves a finished run's status as it was (the stream reads finished once the server
    # ends it at its stop), so this one still says its server runs until it is too old for that. Either sentence of
    # a server that does not run is right; the pending one never is.
    def stopped_or_old(status):
        return status["summary"] == "server_stopped" or ev._written_long_ago(status) is not None

    deadline = time.monotonic() + 30
    while not stopped_or_old(ev.read_watchdog(run / "watchdog.json")):
        assert time.monotonic() < deadline
        time.sleep(0.1)
    said = _readers(run, tmp_path)
    for reader in ("read_server_report", "all_ranks_evidence", "--rank all"):
        assert ev.MISSING_SERVER_STOPPED in said[reader] or "the server's status was last written" in said[reader], \
            (reader, said[reader][:600])
    for reader, words in said.items():
        assert "is running and has not reported" not in words, (reader, words[:600])


def test_a_status_that_says_the_server_stopped(tmp_path):
    """The status a server writes at a clean stop for a run it watched (`server_stopped`): the readers say the server
    stopped, and nothing about a judge running beside it, though the status's last words were of one."""
    store = _store(tmp_path, SENTENCES["protocol 6, a judge attached"])
    path = store / "runs" / "r" / "watchdog.json"
    status = json.loads(path.read_text(encoding="utf-8"))
    status.update(summary="server_stopped", server_running=False)
    path.write_text(json.dumps(status), encoding="utf-8")
    look = ev.read_server_report(store / "runs" / "r" / "rank=0")
    assert (look["state"], look["reason"]) == ("missing", ev.MISSING_SERVER_STOPPED)
    [entry] = ev.all_ranks_evidence(store / "runs" / "r")["ranks"]
    assert entry["detection"]["reason"] == ev.MISSING_SERVER_STOPPED
    out = _run(str(store / "runs" / "r"), "--rank", "all", "-o", str(tmp_path / "all.json"), cwd=tmp_path)
    assert ev.MISSING_SERVER_STOPPED in out and "is running and has not reported" not in out, out


def test_a_server_under_serve_killed(tmp_path):
    server, run, client = _not_reported(tmp_path, "killed")
    server.kill()
    client.close()
    status = ev.read_watchdog(run / "watchdog.json")
    assert status["server_running"] is True and status["summary"] != "server_stopped"
    deadline = time.monotonic() + 30
    while ev._written_long_ago(ev.read_watchdog(run / "watchdog.json")) is None:  # old once two refreshes went by
        assert time.monotonic() < deadline
        time.sleep(0.1)
    said = _readers(run, tmp_path)
    for reader in ("read_server_report", "all_ranks_evidence", "--rank all"):
        assert "the server's status was last written" in said[reader] and "nothing says a judge runs" in said[reader]
        assert "is running and has not reported" not in said[reader], (reader, said[reader])
    assert "is running and has not reported" not in said["runs --json"]
