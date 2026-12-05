"""Two changes to the sender asked for by the coordinator of wave 1 on Dec 4, 2026, beside the upload proof: a stream
or heartbeat to a loopback endpoint never goes through an HTTP proxy (gRPC reads `https_proxy`, `http_proxy` and
`grpc_proxy` and makes no exception for loopback, so a token for a local server was readable by the proxy), and
`end_unknown=True`, for a send made after the job, declares the end message but sends no end at a close that was
given none, so the server records the rank as closed without notice instead of finished. Added by lane P of wave 1.
"""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
pa_flight = pytest.importorskip("pyarrow.flight")

from flight_fake_server import ProofServer  # noqa: E402
from tensorquill import flight  # noqa: E402

RUN = "r"
NO_PROXY = ("grpc.enable_http_proxy", 0)


def step(n: int) -> bytes:
    return b'{"run_id":"r","rank":0,"attempt":1,"step":%d,"loss":0.5}\n' % n


class _Serving:
    def __init__(self, server: ProofServer) -> None:
        self.server = server
        self.thread = threading.Thread(target=server.serve, daemon=True)

    def __enter__(self) -> ProofServer:
        self.thread.start()
        return self.server

    def __exit__(self, *_) -> None:
        self.server.shutdown()
        self.thread.join(10)


class _Proxy:
    """A listener standing for an HTTP proxy: it counts the connections made to it and closes each at once."""

    def __init__(self) -> None:
        self.socket = socket.socket()
        self.socket.bind(("127.0.0.1", 0))
        self.socket.listen(16)
        self.socket.settimeout(0.2)
        self.port = self.socket.getsockname()[1]
        self.connections = 0
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while not self.stopped.is_set():
            try:
                conn, _ = self.socket.accept()
            except (socket.timeout, OSError):
                continue
            self.connections += 1
            conn.close()

    def close(self) -> None:
        self.stopped.set()
        self.thread.join(5)
        self.socket.close()


@pytest.fixture
def proxy(monkeypatch):
    found = _Proxy()
    for name in ("https_proxy", "http_proxy", "grpc_proxy", "HTTPS_PROXY", "HTTP_PROXY"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{found.port}")
    for name in ("no_proxy", "NO_PROXY", "no_grpc_proxy"):
        monkeypatch.delenv(name, raising=False)
    yield found
    found.close()


def test_a_stream_to_a_loopback_server_does_not_go_through_the_proxy(tmp_path, proxy):
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(step(0) + step(1))
    with _Serving(ProofServer()) as server:
        sender = flight.FlightSender(path, server.endpoint, RUN, 0, batch_seconds=0.05, poll_seconds=0.02,
                                     backoff_base=0.01, backoff_cap=0.05, keepalive_seconds=0)
        assert sender.close(timeout=10) is True
    assert proxy.connections == 0
    assert len(server.batches) == 1


class _Clients:
    """Records the options each `FlightClient` is made with, and makes it as asked."""

    def __init__(self, monkeypatch) -> None:
        self.made: list[tuple[str, dict]] = []
        real = pa_flight.FlightClient

        def made(location, **kwargs):
            self.made.append((str(location), kwargs))
            return real(location, **kwargs)

        monkeypatch.setattr(pa_flight, "FlightClient", made)


@pytest.mark.parametrize("host, loopback", [("127.0.0.1", True), ("localhost", True), ("[::1]", True),
                                            ("127.0.0.2", True), ("192.0.2.1", False), ("example.invalid", False)])
def test_the_sender_and_the_heartbeat_turn_the_proxy_off_for_loopback_alone(tmp_path, monkeypatch, host, loopback):
    clients = _Clients(monkeypatch)
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(step(0))
    endpoint = f"grpc://{host}:9"  # nothing listens: only the client's options are looked at
    sender = flight.FlightSender(path, endpoint, RUN, 0, poll_seconds=0.02, backoff_base=0.01, backoff_cap=0.05,
                                 keepalive_seconds=0)
    beat = flight.Heartbeat(endpoint, RUN, 0, interval=0.05)
    location = flight._location(endpoint)

    def mine():  # clients made for this test's endpoint: a client an earlier test's sender makes is not judged
        return [(where, kwargs) for where, kwargs in clients.made if where == location]

    deadline = time.monotonic() + 10
    while len(mine()) < 2:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    beat.close()
    sender.close(timeout=0.2)
    assert len(mine()) >= 2
    for location, kwargs in mine():
        options = kwargs.get("generic_options") or []
        assert (NO_PROXY in options) is loopback, (location, options)


@pytest.mark.parametrize("host", ["localhost", "LocalHost", "localhost.", "[localhost]", "127.0.0.1", "127.255.255.254",
                                  "127.0.0.1.", "::1", "[::1]", "0:0:0:0:0:0:0:1", "::ffff:127.0.0.1",
                                  "[::ffff:7f00:1]", "::FFFF:127.1.2.3"])
def test_these_hosts_are_loopback(host, monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _no_lookup)
    monkeypatch.setattr(socket, "gethostbyname", _no_lookup)
    assert flight._is_loopback(host) is True


@pytest.mark.parametrize("host", ["localhost.example", "127.0.0.1.example", "127.0.0.1@evil", "128.0.0.1",
                                  "0.0.0.0", "::", "::2", "::ffff:128.0.0.1", "::1%lo0", "0127.0.0.1", "127.1",
                                  "2130706433", "127.0.0.256", "loopback-only.test", "", "[::1"])
def test_these_hosts_are_not_and_no_name_is_looked_up(host, monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _no_lookup)
    monkeypatch.setattr(socket, "gethostbyname", _no_lookup)
    assert flight._is_loopback(host) is False


def _no_lookup(*args, **kwargs):
    raise AssertionError("a name was looked up")


def _ends(server: ProofServer) -> list[dict]:
    return [metadata for metadata, _ in server.batches if "rank_end" in metadata]


def test_end_unknown_declares_the_end_message_and_sends_no_end_at_a_bare_close(tmp_path):
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(step(0) + step(1))
    with _Serving(ProofServer()) as server:
        sender = flight.FlightSender(path, server.endpoint, RUN, 0, batch_seconds=0.05, poll_seconds=0.02,
                                     keepalive_seconds=0, sends_end=True, end_unknown=True)
        assert sender.close(timeout=10) is True
    assert _ends(server) == []
    data = [metadata for metadata, _ in server.batches if "start_byte_offset" in metadata]
    assert data and all(metadata["end_version"] == 1 for metadata in data)


def test_end_unknown_alone_declares_the_end_message(tmp_path):
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(step(0))
    with _Serving(ProofServer()) as server:
        sender = flight.FlightSender(path, server.endpoint, RUN, 0, batch_seconds=0.05, poll_seconds=0.02,
                                     keepalive_seconds=0, end_unknown=True)
        assert sender.close(timeout=10) is True
    data = [metadata for metadata, _ in server.batches if "start_byte_offset" in metadata]
    assert data and _ends(server) == [] and all(metadata.get("end_version") == 1 for metadata in data)


def test_end_unknown_still_sends_an_end_it_is_given(tmp_path):
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(step(0))
    with _Serving(ProofServer()) as server:
        sender = flight.FlightSender(path, server.endpoint, RUN, 0, batch_seconds=0.05, poll_seconds=0.02,
                                     keepalive_seconds=0, sends_end=True, end_unknown=True)
        assert sender.close(timeout=10, end={"state": "closed", "outcome": "raised"}) is True
    assert [m["rank_end"] for m in _ends(server)] == [{"state": "closed", "outcome": "raised"}]


def test_without_end_unknown_a_bare_close_sends_the_closed_end_as_before(tmp_path):
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(step(0))
    with _Serving(ProofServer()) as server:
        sender = flight.FlightSender(path, server.endpoint, RUN, 0, batch_seconds=0.05, poll_seconds=0.02,
                                     keepalive_seconds=0, sends_end=True)
        assert sender.close(timeout=10) is True
    assert [m["rank_end"] for m in _ends(server)] == [flight.CLOSED_END]
