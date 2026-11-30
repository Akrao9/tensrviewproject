"""What the readers say of a rank whose report is missing, by what the run's status says of the ranks with no current
report. Three cases: a server with the judge's intake on (under `python -m tensorquill serve`) whose judge has not
reported on the rank yet (the server's `JUDGE_PENDING` sentence); a server started on its own (`NO_JUDGE`); and an
older server's status, started with `--no-detect`. Under `serve` the readers say the judge is running and has not
reported on this rank yet, and do not send the user to start what is already running; the other two keep the
sentence that names `python -m tensorquill serve`. Held through `read_server_report`, the all-ranks view in Python
and on the command line (`--rank all`), `runs` (text and `--json`) and the MCP server's `get_all_ranks_status`.
The server's sentences are read from server/src/watchdog.rs (`test_evidence_all_ranks_view.SENTENCES`).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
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
