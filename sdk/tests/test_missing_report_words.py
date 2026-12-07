"""What the readers say of a rank whose report is missing, by what the run's status says of the ranks with no current
report. A status is what the server last wrote, and it is not written again for a finished run, nor at a stop when
the run had finished, nor after a kill: so the readers say only what the status said, and when (its own
`written_at_ms`), in the past tense, and never that a judge or a server runs now nor to start one. The cases: a
server with the judge's intake on (under `python -m tensorquill serve`) whose judge had not reported on the rank
(the server's `JUDGE_PENDING` sentence); a status that says its server had stopped; a server started on its own
(`NO_JUDGE`); and an older server's status, started with `--no-detect`. The last two keep the sentence that names
`python -m tensorquill serve`. Held through `read_server_report`, the all-ranks view in Python and on the command
line (`--rank all`), `runs` (text and `--json`) and the MCP server's `get_all_ranks_status`; on real stores under
`serve` not reported yet, then stopped with SIGTERM, killed, and with the run finished while it runs. The all-ranks
view reads the status once, whatever the number of ranks. The server's sentences are read from
server/src/watchdog.rs (`test_evidence_all_ranks_view.SENTENCES`). Until Dec 1, 2026 the pending sentence said the
judge "is running", which a finished run's status went on saying for as long as it was read, the server stopped or
not.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import evidence_rank, evidence_status, evidence_watch

from test_evidence_all_ranks_view import SENTENCES

SDK = Path(__file__).resolve().parents[1]
AGO = r" \((\d+) s ago\)"
PENDING = re.compile(re.escape(ev.MISSING_JUDGE_PENDING).replace(re.escape("{written}"), AGO))
STOPPED = re.compile(re.escape(ev.MISSING_SERVER_STOPPED).replace(re.escape("{written}"), AGO))
NO_JUDGE = re.compile(re.escape(ev.MISSING_NO_JUDGE))
# Words no reader may use of a rank with no report: a claim about a process now, or a word to start one where a
# judge was attached.
PRESENT = ("is running", "runs the judge beside")
CASES = {
    "under serve, not reported yet": (SENTENCES["protocol 6, a judge attached"], "active", PENDING),
    "a status that says its server had stopped": (SENTENCES["protocol 6, a judge attached"], "server_stopped", STOPPED),
    "a server on its own": (SENTENCES["protocol 6, no judge attached"], "active", NO_JUDGE),
    "an older server with --no-detect": (" (this server runs with --no-detect)", "active", NO_JUDGE),
}
WRITTEN_AGO = 42  # seconds before the test, by the status's own clock


def _store(tmp_path: Path, words: str, summary: str = "active") -> Path:
    """A run of one rank with a stored part and no report, and a status written `WRITTEN_AGO` seconds ago that says
    `words` of its unknown ranks."""
    store = tmp_path / "store"
    folder = store / "runs" / "r" / "rank=0"
    (folder / "attempt=1").mkdir(parents=True)
    (folder / "attempt=1" / "part-00000000-00000009.parquet").write_bytes(b"")
    status = {"schema_version": 1, "run_id": "r", "summary": summary, "server_running": summary != "server_stopped",
              "written_at_ms": int((time.time() - WRITTEN_AGO) * 1000), "world_size": 1,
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


def _said(pattern: re.Pattern, text: str, ago: int | None = None) -> None:
    found = pattern.search(text)
    assert found, (pattern.pattern, text[:2000])
    if ago is not None and pattern is not NO_JUDGE:
        assert abs(int(found.group(1)) - ago) <= 5, found.group(0)
    if pattern is not NO_JUDGE:
        assert not any(word in found.group(0) for word in PRESENT) and "python -m tensorquill serve" not in found.group(0)


def test_the_sentences_say_nothing_of_a_process_now():
    for sentence in (ev.MISSING_JUDGE_PENDING, ev.MISSING_SERVER_STOPPED):
        assert "{written}" in sentence and not any(word in sentence for word in PRESENT)
        assert "python -m tensorquill serve" not in sentence
    assert "python -m tensorquill serve" in ev.MISSING_NO_JUDGE


@pytest.mark.parametrize("case", list(CASES))
def test_read_server_report_and_the_all_ranks_view(tmp_path, case):
    words, summary, said = CASES[case]
    store = _store(tmp_path, words, summary)
    look = ev.read_server_report(store / "runs" / "r" / "rank=0")
    assert look["state"] == "missing"
    _said(said, look["reason"], WRITTEN_AGO)
    [entry] = ev.all_ranks_evidence(store / "runs" / "r")["ranks"]
    _said(said, entry["detection"]["reason"], WRITTEN_AGO)


@pytest.mark.parametrize("case", list(CASES))
def test_the_command_line_all_ranks_view(tmp_path, case):
    words, summary, said = CASES[case]
    store = _store(tmp_path, words, summary)
    out = _run(str(store / "runs" / "r"), "--rank", "all", "-o", str(tmp_path / "all.json"), cwd=tmp_path)
    assert "rank 0 (missing): " in out, out
    _said(said, out, WRITTEN_AGO)
    for other in (PENDING, STOPPED, NO_JUDGE):
        assert other is said or not other.search(out), out


@pytest.mark.parametrize("case", list(CASES))
def test_runs(tmp_path, case):
    words, summary, said = CASES[case]
    store = _store(tmp_path, words, summary)
    for out in (_run("runs", str(store), cwd=tmp_path), _run("runs", str(store), "--json", cwd=tmp_path)):
        assert "1 of its ranks have no current report" in out or '"r"' in out, out
        if said is not NO_JUDGE:
            assert not NO_JUDGE.search(out) and "python -m tensorquill serve runs the judge" not in out


@pytest.mark.parametrize("case", list(CASES))
def test_the_mcp_server_s_all_ranks_status(tmp_path, case):
    words, summary, said = CASES[case]
    store = _store(tmp_path, words, summary)
    from test_mcp_server import Client

    client = Client(store / "runs" / "r", cwd=tmp_path, log=tmp_path / "mcp.log")
    try:
        client.initialize()
        answer = json.dumps(client.call("get_all_ranks_status"))
    finally:
        client.kill()
    _said(said, answer)
    for other in (PENDING, STOPPED, NO_JUDGE):
        assert other is said or not other.search(answer), answer[:2000]


# --- the status read once per view -------------------------------------------------------------------------------


def _many(tmp_path: Path, ranks: int) -> Path:
    """A run of `ranks` ranks, each with a stored part and no report, under a fresh status of a server under serve."""
    run = tmp_path / f"store-{ranks}" / "runs" / "r"
    for rank in range(ranks):
        (run / f"rank={rank}" / "attempt=1").mkdir(parents=True)
        (run / f"rank={rank}" / "attempt=1" / "part-00000000-00000009.parquet").write_bytes(b"")
    status = {"schema_version": 1, "run_id": "r", "summary": "active", "written_at_ms": int(time.time() * 1000), "world_size": ranks,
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

    for module in (ev, evidence_status, evidence_rank, evidence_watch):
        monkeypatch.setattr(module, "read_watchdog", counted)
    view = ev.all_ranks_evidence(run)
    assert all(PENDING.fullmatch(entry["detection"]["reason"]) for entry in view["ranks"]) and len(view["ranks"]) == ranks
    assert len(reads) == 1, reads[:5]
    # One rank read on its own reads the status beside it, once.
    reads.clear()
    assert PENDING.fullmatch(ev.read_server_report(run / "rank=3")["reason"]) and len(reads) == 1


# --- a real server under serve: not reported yet, stopped, killed, finished -------------------------------------


def _readers(run: Path, tmp_path: Path) -> dict[str, str]:
    """What each reader says of rank 0 with no report: read_server_report, the all-ranks view, and on the command
    line the all-ranks view and runs."""
    look = ev.read_server_report(run / "rank=0")
    assert look["state"] == "missing", look
    [entry] = [e for e in ev.all_ranks_evidence(run)["ranks"] if e["rank"] == 0]
    return {"read_server_report": look["reason"], "all_ranks_evidence": entry["detection"]["reason"],
            "--rank all": _run(str(run), "--rank", "all", "-o", str(tmp_path / "all.json"), cwd=tmp_path),
            "runs --json": _run("runs", str(run.parent.parent), "--json", cwd=tmp_path)}


def _says(said: dict[str, str], pattern: re.Pattern) -> None:
    for reader, words in said.items():
        if reader != "runs --json":
            _said(pattern, words)
        assert not any(word in words for word in ("is running and has not reported", "the server is not writing it")), \
            (reader, words[:600])


def _wait_for(condition, what: str, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, f"waited {timeout:.0f} s for {what}"
        time.sleep(0.05)


class _Stream:
    """Rank 0's rows of `run` given over one DoPut stream, held open as a training job holds it, until `close`."""

    def __init__(self, endpoint: str, run: str = "r") -> None:
        pa = pytest.importorskip("pyarrow")
        fl = pytest.importorskip("pyarrow.flight", reason="pyarrow is not installed")
        from _judge_harness import bearer
        from conftest import ProofSource
        from tensorquill import flight

        rows = [flight.record_to_row({"schema_version": 1, "run_id": run, "rank": 0, "attempt": 1, "step": s,
                                      "ts": float(s), "grad_norm": 1.0}) for s in range(10)]
        batch, proof = ProofSource(run).prove(pa.RecordBatch.from_pylist(rows, schema=flight.flight_schema()), 100)
        self.client = fl.FlightClient(endpoint)
        self.writer, self.reader = self.client.do_put(fl.FlightDescriptor.for_path("runs", run, "rank=0"), batch.schema,
                                                      fl.FlightCallOptions(headers=bearer(endpoint)))
        self.writer.write_with_metadata(batch, pa.py_buffer(json.dumps(
            {"schema_version": flight.SCHEMA_VERSION, "run_id": run, "rank": 0, "min_step": 0, "max_step": 9,
             "end_byte_offset": 100, **proof}).encode()))
        self.reader.read()  # the acknowledgement

    def close(self) -> None:
        for step in (self.writer.done_writing, self.writer.close, self.client.close):
            try:
                step()
            except Exception:  # noqa: BLE001  a stream the server already ended
                pass


def _status(run: Path) -> dict:
    return ev.read_watchdog(run / "watchdog.json") or {}


def _not_reported(tmp_path: Path, name: str):
    """`python -m tensorquill serve` whose judge looks once at its start and then not for an hour, given rank 0's
    rows after that look over a stream held open: waits until the status says the judge has not yet reported on the
    rank, the stream is open and the rank has no report. Returns the server, the run's folder and the stream."""
    from _judge_harness import HAS_BINARY, JudgedServer, start_server, stored_rows

    pytest.importorskip("pyarrow.flight", reason="pyarrow is not installed")
    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    store = tmp_path / name
    # The judge looks once as serve starts (0 to 0.06 s after "listening"), then not for an hour: rows that arrive
    # before that look ends are reported on at it, and the rank is never pending. So a run is stored first by a bare
    # server, and the rows go only once the judge has reported on that run, which proves its first look is over.
    bare = start_server(store, "--flush-steps", "5", "--flush-seconds", "0.2", judge=False)
    try:
        seed = _Stream(bare.endpoint, "seed")
        seed.close()
        _wait_for(lambda: len(stored_rows(store, "seed", 0)) == 10, "the seed run's rows stored")
    finally:
        bare.terminate()
    server = JudgedServer(store, 0, "--flush-steps", "5", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3",
                          interval=3600)
    _wait_for(lambda: (store / "runs" / "seed" / "rank=0" / "incidents.json").exists(), "the judge's first look")
    stream = _Stream(server.endpoint)
    run = store / "runs" / "r"
    _wait_for(lambda: ev._JUDGE_PENDING_WORDS in json.dumps(_status(run).get("run_state"))
              and [r.get("stream") for r in _status(run).get("ranks", ())] == ["open"], "the pending status")
    assert not (run / "rank=0" / "incidents.json").exists()
    return server, run, stream


def test_under_serve_not_reported_yet_then_stopped(tmp_path):
    server, run, stream = _not_reported(tmp_path, "stopped")
    try:
        _says(_readers(run, tmp_path), PENDING)
    finally:
        assert server.terminate() == 0
        stream.close()
    assert not (run / "rank=0" / "incidents.json").exists()
    status = _status(run)
    # The server's last write says it stopped for a run whose stream was open; the readers say that, and when.
    assert status["summary"] == "server_stopped", json.dumps(status)[:2000]
    _says(_readers(run, tmp_path), STOPPED)


def test_under_serve_killed(tmp_path):
    server, run, stream = _not_reported(tmp_path, "killed")
    server.kill()
    stream.close()
    status = _status(run)
    assert status["server_running"] is True and status["summary"] != "server_stopped"
    time.sleep(2)  # the status, never written again, only grows older: the readers say when it was written
    said = _readers(run, tmp_path)
    _says(said, PENDING)
    assert int(PENDING.search(said["read_server_report"]).group(1)) >= 2


def test_under_serve_the_run_finished_and_the_server_still_runs(tmp_path):
    """A finished run's status is not written again while its server runs: the readers say what it said, and when,
    however long ago that was; the server's stop leaves it as it was too."""
    server, run, stream = _not_reported(tmp_path, "finished")
    try:
        stream.close()
        _wait_for(lambda: _status(run).get("summary") == "finished", "the finished status")
        written = _status(run)["written_at_ms"]
        time.sleep(2)
        assert _status(run)["written_at_ms"] == written
        said = _readers(run, tmp_path)
        _says(said, PENDING)
        assert int(PENDING.search(said["read_server_report"]).group(1)) >= 2
    finally:
        assert server.terminate() == 0
    assert _status(run)["summary"] == "finished"
    _says(_readers(run, tmp_path), PENDING)


# --- a status time that is no time ----------------------------------------------------------------------------------

NO_TIMES = {"an integer of 400 digits": 10**400, "0": 0, "-1": -1, "true": True, "text": "x", "NaN": float("nan"),
            "a year ahead": None}


@pytest.mark.parametrize("name", list(NO_TIMES))
def test_a_status_time_that_is_no_time_gives_no_age_and_never_raises(tmp_path, name):
    """`written_at_ms` too large for a float (`math.isfinite` raised OverflowError on it, out of read_server_report
    and the all-ranks view, and `--rank all` ended with status 1), 0, negative, a bool, text, NaN or a year ahead:
    every reader that turns a status's time into an age (`evidence.status_time_ms`: the missing report's sentence,
    the status's age for `status_old`, the watcher's age tracker) says no age and goes on."""
    value = NO_TIMES[name] if name != "a year ahead" else int((time.time() + 365 * 86400) * 1000)
    store = _store(tmp_path, SENTENCES["protocol 6, a judge attached"])
    path = store / "runs" / "r" / "watchdog.json"
    status = json.loads(path.read_text(encoding="utf-8"))
    status.update(written_at_ms=value, server_running=True, refresh_seconds=10**400 if name == "true" else 3.0)
    path.write_text(json.dumps(status), encoding="utf-8")
    assert ev.status_time_ms(value) is None and ev.status_age_seconds(value) is None
    expected = ev.MISSING_JUDGE_PENDING.format(written="")
    assert ev.read_server_report(store / "runs" / "r" / "rank=0")["reason"] == expected
    view = ev.all_ranks_evidence(store / "runs" / "r")
    assert view["ranks"][0]["detection"]["reason"] == expected
    assert "status_old" not in json.dumps(view["run_state"])
    loaded = ev.read_watchdog(path)
    assert ev._status_age(loaded) is None and ev._StatusAgeTracker().check(loaded) is None
    out = _run(str(store / "runs" / "r"), "--rank", "all", "-o", str(tmp_path / "all.json"), cwd=tmp_path)
    assert expected in out and " s ago)" not in out


def test_a_sane_status_time_gives_its_age():
    now = time.time()
    assert abs(ev.status_age_seconds(int((now - 90) * 1000)) - 90) < 5
    assert ev.status_age_seconds((now + 60) * 1000) == 0.0  # a clock a minute ahead: no age below 0
