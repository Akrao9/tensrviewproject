"""`python -m tensorquill serve` gives the server it starts a fresh senders' token (TENSORQUILL_TOKEN) unless one is
given, so a stream without it is refused on loopback too, and hands the token to the senders of the same user on the
same host in a file of mode 0600 (`flight.serve_token_path`), removed when serve ends. Before Dec 4, 2026 a server
on loopback took a stream from any process that reached its port, and one row with a huge attempt hid a rank's real
steps from the default view. The sender reads the file at each connection when no token is given, the endpoint is
loopback as written and TENSORQUILL_TOKEN is not set. A bare server started without serve is unchanged.

Every test runs `serve` and the real binary (`_judge_harness.JudgedServer`, `test_flight_e2e.Server`), with the
state folder the session's conftest sets.
"""

from __future__ import annotations

import http.client
import json
import os
import stat
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

sys.path.insert(0, str(Path(__file__).parent))

from _judge_harness import HAS_BINARY, JudgedServer, judged  # noqa: E402
from tensorquill.flight import FlightSender, Heartbeat, serve_token_path, served_token  # noqa: E402
from test_flight_e2e import Server, stored_records  # noqa: E402

needs_server = pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")  # as the harness says it

LINE = "the senders' token is in "


def _lines(path: Path, run_id: str, steps: range) -> Path:
    with open(path, "a", encoding="utf-8") as file:
        for step in steps:
            file.write(json.dumps({"schema_version": 1, "run_id": run_id, "rank": 0, "step": step, "ts": 1.0,
                                   "grad_norm": 0.5}) + "\n")
    return path


def _wait(ready, seconds: float = 20.0) -> None:
    deadline = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def _http_address(server: JudgedServer) -> str:
    _wait(lambda: any(line.startswith("tensorquill-server http on ") for line in server.out))
    line = next(line for line in server.out if line.startswith("tensorquill-server http on "))
    return line[len("tensorquill-server http on "):].strip()


@pytest.fixture(autouse=True)
def _no_token_in_the_environment(monkeypatch):
    monkeypatch.delenv("TENSORQUILL_TOKEN", raising=False)


def test_the_senders_token_goes_only_to_a_loopback_endpoint_of_its_port(tmp_path, monkeypatch):
    """The file is read for an endpoint whose host is loopback as written (no lookup) and whose port is the file's;
    a token is never sent to another host from it."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    path = serve_token_path(50999)
    assert path == tmp_path / "tensorquill" / "serve-50999.token"
    path.parent.mkdir(parents=True)
    path.write_text("the-token\n", encoding="utf-8")
    for endpoint in ("grpc://127.0.0.1:50999", "grpc://localhost:50999", "grpc://[::1]:50999",
                     "grpc+tls://127.0.0.2:50999"):
        assert served_token(endpoint) == "the-token", endpoint
    for endpoint in ("grpc://10.0.0.5:50999", "grpc://example.com:50999", "grpc://[2001:db8::1]:50999",
                     "grpc://127.0.0.1:50998", "grpc://127.0.0.1"):
        assert served_token(endpoint) is None, endpoint
    monkeypatch.delenv("XDG_STATE_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert serve_token_path(1) == tmp_path / "home" / ".local" / "state" / "tensorquill" / "serve-1.token"
    monkeypatch.setenv("HOME", "relative")
    assert serve_token_path(1) is None


@needs_server
def test_a_sender_with_nothing_set_reaches_serve_and_a_stream_without_the_token_is_refused(tmp_path, capfd):
    store = tmp_path / "store"
    server = JudgedServer(store, 0, "--flush-seconds", "0.2", "--watchdog-seconds", "0.3")
    beat = None
    try:
        path = serve_token_path(server.port)
        assert path is not None and path.is_file()
        found = path.stat()
        assert stat.S_IMODE(found.st_mode) == 0o600            # no other user can read it
        if hasattr(os, "getuid"):
            assert found.st_uid == os.getuid()
        token = path.read_text(encoding="utf-8").strip()
        assert len(token) >= 40
        said = [line for line in server.err if LINE in line]
        assert len(said) == 1 and str(path) in said[0] and "another host" in said[0], server.err

        sent = _lines(tmp_path / "tok.rank0.jsonl", "tok", range(30))
        assert FlightSender(sent, server.endpoint, "tok", 0).close(20) is True        # nothing set: the file's token
        beat = Heartbeat(server.endpoint, "tok", 0, interval=0.2)
        _wait(lambda: beat.sent >= 1, 10)                                               # so do its heartbeats
        _wait(lambda: judged(store, "tok", {0: 29}))

        for given in ("", "not-it"):                                                    # no token, a wrong one
            other = _lines(tmp_path / f"bad{len(given)}.rank0.jsonl", f"bad{len(given)}", range(5))
            refused = FlightSender(other, server.endpoint, f"bad{len(given)}", 0, token=given, backoff_cap=0.2)
            assert refused.close(2) is False
            assert "Bearer token" in str(refused.last_error)
        silent = Heartbeat(server.endpoint, "bad0", 0, token="", interval=0.1)
        time.sleep(1.0)
        silent.close()
        assert silent.sent == 0
    finally:
        if beat is not None:
            beat.close()
        assert server.terminate() == 0
    assert [r["step"] for r in stored_records(store, "tok")] == list(range(30))
    assert not (store / "runs" / "bad0").exists() and not (store / "runs" / "bad8").exists()
    assert not path.exists()                                                            # removed when serve ended
    printed = capfd.readouterr()
    for text in (printed.out, printed.err, "\n".join(server.out), "\n".join(server.err)):
        assert token not in text                                                        # nothing prints the token


@needs_server
def test_the_judges_token_is_another_secret_and_the_judge_still_reports(tmp_path):
    store = tmp_path / "store"
    server = JudgedServer(store, 0, "--flush-seconds", "0.2", "--watchdog-seconds", "0.3")
    try:
        token = serve_token_path(server.port).read_text(encoding="utf-8").strip()
        assert FlightSender(_lines(tmp_path / "j.rank0.jsonl", "j", range(10)), server.endpoint, "j", 0).close(20)
        _wait(lambda: judged(store, "j", {0: 9}))                                       # the judge's intake takes its own
        host, port = _http_address(server).rsplit(":", 1)
        connection = http.client.HTTPConnection(host, int(port), timeout=5)
        try:
            body = json.dumps({"x": 1}).encode()
            connection.request("PUT", "/v1/judge/runs/j/ranks/0/report", body=body,
                               headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
            answer = connection.getresponse()
            answer.read()
        finally:
            connection.close()
        assert answer.status == 401                                                     # the senders' token is not it
    finally:
        assert server.terminate() == 0


@needs_server
def test_a_stale_token_file_from_a_killed_serve_stops_neither_the_next_serve_nor_a_sender(tmp_path, capfd):
    first = JudgedServer(tmp_path / "a", 0, "--flush-seconds", "0.2")
    port = first.port
    path = serve_token_path(port)
    stale = path.read_text(encoding="utf-8").strip()
    first.kill()                                                                        # SIGKILL: the file is left
    assert path.read_text(encoding="utf-8").strip() == stale

    # A server on that port with another token: the sender presents the stale one, is refused, says so once and
    # does not hang at its close.
    other = Server(tmp_path / "b", port, "--token", "another-secret")
    try:
        refused = FlightSender(_lines(tmp_path / "r.rank0.jsonl", "r", range(5)), other.endpoint, "r", 0,
                               backoff_base=0.05, backoff_cap=0.1)
        _wait(lambda: "Bearer token" in str(refused.last_error), 10)
        time.sleep(1.0)                                                                 # some ten retries more
        started = time.monotonic()
        assert refused.close(1) is False
        assert time.monotonic() - started < 3.0
    finally:
        other.terminate()
    said = capfd.readouterr().err
    assert said.count(f"streaming to {other.endpoint} is failing") == 1, said

    # A sender started while the stale file is there and nothing listens reaches the next serve once it is up:
    # the next serve starts on the same port, replaces the file, and the sender reads it at its next connection.
    waiting = FlightSender(_lines(tmp_path / "w.rank0.jsonl", "w", range(8)), f"grpc://127.0.0.1:{port}", "w", 0,
                           backoff_base=0.05, backoff_cap=0.2)
    time.sleep(0.5)
    second = JudgedServer(tmp_path / "c", port, "--flush-seconds", "0.2")
    try:
        fresh = path.read_text(encoding="utf-8").strip()
        assert fresh != stale and stat.S_IMODE(path.stat().st_mode) == 0o600
        assert waiting.close(20) is True
        assert FlightSender(_lines(tmp_path / "n.rank0.jsonl", "n", range(3)), second.endpoint, "n", 0).close(20)
    finally:
        assert second.terminate() == 0
    assert [r["step"] for r in stored_records(tmp_path / "c", "w")] == list(range(8))
    assert not path.exists()


@needs_server
def test_serve_removes_the_file_only_while_it_holds_its_own_token(tmp_path):
    server = JudgedServer(tmp_path / "store", 0)
    path = serve_token_path(server.port)
    try:
        path.write_text("another-serve-wrote-this\n", encoding="utf-8")
    finally:
        assert server.terminate() == 0
    try:
        assert path.read_text(encoding="utf-8") == "another-serve-wrote-this\n"
    finally:
        path.unlink()


@needs_server
def test_a_token_given_by_the_user_is_used_as_it_is_and_no_file_is_written(tmp_path):
    server = JudgedServer(tmp_path / "store", 0, "--flush-seconds", "0.2", env={"TENSORQUILL_TOKEN": "users-own"})
    try:
        path = serve_token_path(server.port)
        assert not path.exists()
        assert not any(LINE in line for line in server.err)
        given = _lines(tmp_path / "g.rank0.jsonl", "g", range(4))
        assert FlightSender(given, server.endpoint, "g", 0, token="users-own").close(20) is True
        nothing = _lines(tmp_path / "x.rank0.jsonl", "x", range(4))
        assert FlightSender(nothing, server.endpoint, "x", 0, backoff_cap=0.2).close(2) is False
    finally:
        assert server.terminate() == 0
