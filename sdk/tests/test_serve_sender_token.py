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
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

sys.path.insert(0, str(Path(__file__).parent))

from _judge_harness import HAS_BINARY, JudgedServer, judged  # noqa: E402
from tensorquill import flight as flight_module  # noqa: E402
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


def _said(server: JudgedServer) -> None:
    """Waits for serve's line about the senders' token: serve's lines are read on a thread of the harness, so the line
    can come after the server's own first lines."""
    try:
        _wait(lambda: any(LINE in line for line in server.err), 20)
    except AssertionError:
        raise AssertionError(server.err) from None


def _http_address(server: JudgedServer) -> str:
    _wait(lambda: any(line.startswith("tensorquill-server http on ") for line in server.out))
    line = next(line for line in server.out if line.startswith("tensorquill-server http on "))
    return line[len("tensorquill-server http on "):].strip()


@pytest.fixture(autouse=True)
def _no_token_in_the_environment(monkeypatch):
    monkeypatch.delenv("TENSORQUILL_TOKEN", raising=False)


def _private_token(path: Path, text: str = "the-token\n", mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    os.write(handle, text.encode())
    os.close(handle)
    os.chmod(path, mode)


def test_the_senders_token_goes_only_to_a_loopback_endpoint_of_its_port(tmp_path, monkeypatch):
    """The file is read for an endpoint whose host is loopback as written, matched whole (no lookup, no prefix), and
    whose port is the file's; a token is never sent to another host from it. A name that resolves to loopback but is
    not `localhost` itself is not loopback here."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    path = serve_token_path(50999)
    assert path == tmp_path / "tensorquill" / "serve" / "serve-50999.token"
    _private_token(path)
    for endpoint in ("grpc://127.0.0.1:50999", "grpc://localhost:50999", "grpc://LOCALHOST.:50999",
                     "grpc://[::1]:50999", "grpc+tls://127.0.0.2:50999"):
        assert served_token(endpoint) == "the-token", endpoint
    for endpoint in ("grpc://10.0.0.5:50999", "grpc://example.com:50999", "grpc://[2001:db8::1]:50999",
                     "grpc://127.0.0.1:50998", "grpc://127.0.0.1", "grpc://localhost.evil.example:50999",
                     "grpc://127.0.0.1.evil.example:50999", "grpc://127.0.0.1@evil:50999", "grpc://[::1].evil:50999",
                     "grpc://0.0.0.0:50999", "grpc://ip6-localhost:50999", "grpc://localhost-evil:50999",
                     "grpc://:50999"):
        assert served_token(endpoint) is None, endpoint
    monkeypatch.delenv("XDG_STATE_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert serve_token_path(1) == tmp_path / "home" / ".local" / "state" / "tensorquill" / "serve" / "serve-1.token"
    monkeypatch.setenv("HOME", "relative")
    assert serve_token_path(1) is None


@pytest.mark.skipif(not flight_module.HANDS_OVER_TOKENS, reason="no POSIX owners, modes and O_NOFOLLOW here")
def test_a_sender_reads_only_a_private_regular_file_of_its_own_in_a_private_folder(tmp_path, monkeypatch, capfd):
    """Open to others, a symlink (to a file of the user's that is private), a FIFO, a folder open to others or a
    folder that is a symlink: no token is read and the sender says so once. Not run: a file of another user's, which
    needs a second account."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    endpoint = "grpc://127.0.0.1:50997"
    path = serve_token_path(50997)
    _private_token(path)
    assert served_token(endpoint) == "the-token"

    def refused(why: str) -> None:
        flight_module._SAID_TOKEN_FILES.clear()
        assert served_token(endpoint) is None, why
        assert served_token(endpoint) is None, why
        said = capfd.readouterr().err
        assert said.count("is not read") == 1, (why, said)

    os.chmod(path, 0o640)
    refused("group may read it")
    os.chmod(path, 0o600)
    os.chmod(path.parent, 0o750)
    refused("the folder is open to the group")
    os.chmod(path.parent, 0o700)
    secret = tmp_path / "private-key"
    _private_token(tmp_path / "x" / "private-key", "not-a-token\n")
    path.unlink()
    path.symlink_to(tmp_path / "x" / "private-key")
    refused("a symlink to a private file of the user's")
    path.unlink()
    os.mkfifo(path, 0o600)
    refused("a FIFO, read without waiting")
    path.unlink()
    real = tmp_path / "elsewhere"
    _private_token(real / "serve-50997.token")
    path.parent.rmdir()
    path.parent.symlink_to(real)
    refused("the folder is a symlink")
    assert not secret.exists()


@pytest.mark.skipif(not flight_module.HANDS_OVER_TOKENS, reason="no POSIX owners, modes and O_NOFOLLOW here")
def test_the_token_file_is_private_from_its_first_byte_and_never_written_through_a_symlink(tmp_path, monkeypatch):
    """Under umask 000 the descriptor the first byte goes through is already mode 0600; a symlink planted where the
    file goes is replaced, its target untouched; serve's folder, made open to all, is tightened to 0700 while the
    catalog's folder above it is left as it is."""
    from tensorquill import judge

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    path = serve_token_path(50996)
    path.parent.mkdir(parents=True)
    os.chmod(path.parent, 0o777)
    os.chmod(path.parent.parent, 0o777)
    target = tmp_path / "target"
    target.write_text("keep me\n")
    path.symlink_to(target)
    modes: list[int] = []
    real_write = os.write

    def write(handle, data):
        modes.append(stat.S_IMODE(os.fstat(handle).st_mode))
        return real_write(handle, data)

    monkeypatch.setattr(judge.os, "write", write)
    before = os.umask(0)
    try:
        judge._write_sender_token(path, "fresh")
    finally:
        os.umask(before)
    assert modes and set(modes) == {0o600}
    assert not path.is_symlink() and path.read_text() == "fresh\n" and stat.S_IMODE(path.stat().st_mode) == 0o600
    assert target.read_text() == "keep me\n"
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.parent.parent.stat().st_mode) == 0o777
    # A folder that is a symlink is not written through.
    for entry in path.parent.iterdir():
        entry.unlink()
    path.parent.rmdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir(mode=0o700)
    path.parent.symlink_to(elsewhere)
    with pytest.raises(OSError):
        judge._write_sender_token(path, "fresh")
    assert list(elsewhere.iterdir()) == []


@pytest.mark.parametrize("args, env, made", [
    ([], {}, True),
    (["--listen", "127.0.0.1:0"], {}, True),
    (["--listen", "[::1]:0"], {}, True),
    (["--listen", "0.0.0.0:0"], {}, False),
    (["--listen", "10.0.0.5:50051"], {}, False),
    (["--listen", "127.0.0.1:0", "--allow-unauthenticated"], {}, False),
    (["--listen", "127.0.0.1:0", "--token", "mine"], {}, False),
    (["--listen", "127.0.0.1:0", "--token", ""], {}, True),
    (["--listen", "127.0.0.1:0", "--token="], {}, True),
    (["--listen", "127.0.0.1:0"], {"TENSORQUILL_TOKEN": "mine"}, False),
    (["--listen", "127.0.0.1:0"], {"TENSORQUILL_TOKEN": ""}, True),
    (["--records", "out"], {}, False),
])
def test_when_serve_makes_a_senders_token(args, env, made):
    from tensorquill.judge import sender_token_wanted

    if not flight_module.HANDS_OVER_TOKENS:
        made = False
    assert (sender_token_wanted(args, env) is None) is made, sender_token_wanted(args, env)


@needs_server
def test_a_listener_beyond_loopback_with_no_token_of_the_users_is_refused_by_the_server_as_before(tmp_path):
    from _judge_harness import SERVE, serve_env

    done = subprocess.run([*SERVE, "serve", "--listen", "0.0.0.0:0", "--store", str(tmp_path / "store"),
                           "--http-listen", "127.0.0.1:0"], capture_output=True, text=True, timeout=60,
                          env={**serve_env(tmp_path), "XDG_STATE_HOME": os.environ["XDG_STATE_HOME"]})
    assert done.returncode != 0
    assert "refusing to listen on 0.0.0.0:0 without authentication: set TENSORQUILL_TOKEN" in done.stderr, done.stderr
    assert LINE not in done.stderr


@needs_server
@pytest.mark.parametrize("how", ["flag", "environment"])
def test_an_empty_token_is_no_token_and_serve_makes_one(tmp_path, how):
    extra = ("--token", "") if how == "flag" else ()
    env = {"TENSORQUILL_TOKEN": ""} if how == "environment" else None
    server = JudgedServer(tmp_path / "store", 0, "--flush-seconds", "0.2", *extra, env=env)
    try:
        _said(server)
        bare = _lines(tmp_path / "e.rank0.jsonl", "e", range(4))
        refused = FlightSender(bare, server.endpoint, "e", 0, token="", backoff_cap=0.2)
        assert refused.close(2) is False and "Bearer token" in str(refused.last_error)    # a DoPut with no token
        sent = _lines(tmp_path / "f.rank0.jsonl", "f", range(4))
        assert FlightSender(sent, server.endpoint, "f", 0).close(20) is True
    finally:
        assert server.terminate() == 0
    assert not (tmp_path / "store" / "runs" / "e").exists()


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
        _said(server)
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
