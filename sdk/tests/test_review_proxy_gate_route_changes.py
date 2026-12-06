"""Proxy URLs that went through the proxy at 3797aa9d, every row stored, and that the proxy gate of ea3f1bf6 refuses,
outside the one class BREAKING.md names (an "@" after the proxy's address): a user and password with a host gRPC and
urllib still reach, written with a trailing blank or line end, percent-encoded, as an IPv6 address with a zone, or a name with an underscore
(under_score.localhost, which this host resolves to ::1). From
an independent review of ea3f1bf6 (the proxy gate), with dummy credentials, pyarrow 26.0.1 (gRPC 1.81.1) and Python
3.12 on an Apple M1 Pro, Dec 5, 2026: each case here passes at 3797aa9d and fails at ea3f1bf6, where the sender stops
with ProxyUnusable and the trigger posts nothing. Either the gate takes these hosts (none of them holds the user or
password, so neither library prints them), or BREAKING.md and the README name them among the values that now stop the
sender and the trigger. The last test is a leak: a proxy URL urllib cannot read is said whole by the trigger when
no_proxy keeps the webhook off the proxy (fails at both commits).

Decided in round 3 of lane X2 (Dec 5, 2026): the gate stays as strict as it is, the refusal being the safe side, and
BREAKING.md, the changelog and the SDK's README name these classes. So the ten route cases now assert the refusal of
ea3f1bf6 and after, not the base's behaviour: the sender's error is the one sentence that names the variable only,
nothing goes through the proxy and nothing is stored, the trigger posts nothing and keeps the sentence alone, and no
piece of the user or password is in anything said or kept. The leak cases are fixed there (trigger._proxy_of reads
the URL before it asks proxy_bypass, as urllib does)."""

from __future__ import annotations

import json
import socket

import pytest

from connect_proxy import ConnectProxy
from tensorquill import flight

NAME = "tensorquill-remote.invalid"  # resolves nowhere: reached only through a proxy


def zone() -> str:
    """The loopback interface's name, for an IPv6 address with a zone ("lo0" on macOS, "lo" on Linux)."""
    return socket.if_indextoname(1)


SHAPES = {
    "trailing-blank": "http://alice:s3cr3t@127.0.0.1:{port} ",
    "trailing-newline": "http://alice:s3cr3t@127.0.0.1:{port}\n",
    "trailing-carriage-return": "http://alice:s3cr3t@127.0.0.1:{port}\r",
    "percent-encoded-host": "http://alice:s3cr3t@%31%32%37.0.0.1:{port}",
}


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    pytest.importorskip("pyarrow.flight")
    from test_sender_behind_http_proxy import BINARY, Server

    if BINARY is None:
        pytest.skip("tensorquill-server is not built")
    started = Server(tmp_path_factory.mktemp("route-store"))
    yield started
    started.stop()


@pytest.mark.parametrize("shape", list(SHAPES.values()) + ["http://alice:s3cr3t@[::1%25{zone}]:{six}",
                                                          "http://alice:s3cr3t@under_score.localhost:{six}"],
                         ids=list(SHAPES) + ["ipv6-with-zone", "underscore-host"])
def test_a_proxy_url_grpc_went_through_before_is_refused_now(tmp_path, server, shape):
    from test_proxy_gate import SixToFour
    from test_sender_behind_http_proxy import run_child

    with ConnectProxy(route_to="127.0.0.1") as proxy:
        six = SixToFour(proxy.port)
        try:
            value = shape.format(port=proxy.port, six=six.port, zone=zone())
            endpoint = f"grpc://{NAME}:{server.port}"
            assert flight._grpc_proxy_unusable(endpoint, {"https_proxy": value}) == "https_proxy"
            found, stderr, run_id = run_child(tmp_path, endpoint, {"https_proxy": value}, timeout=1.0)
            seen = [line for line in proxy.lines if NAME in line]
        finally:
            six.stop()
    words = flight.proxy_unusable_words("https_proxy")
    assert seen == [], seen
    assert (found["ok"], found["error_type"], found["error"]) == (False, "ProxyUnusable", words)
    assert server.steps(run_id) == []
    assert stderr.count(words) == 1, stderr
    assert "alice" not in stderr + json.dumps(found) and "s3cr3t" not in stderr + json.dumps(found)


@pytest.mark.parametrize("shape", [SHAPES["trailing-blank"], SHAPES["trailing-newline"],
                                   "http://alice:s3cr3t@[::1%25{zone}]:{six}",
                                   "http://alice:s3cr3t@under_score.localhost:{six}"],
                         ids=["trailing-blank", "trailing-newline", "ipv6-with-zone", "underscore-host"])
def test_a_proxy_url_urllib_went_through_before_is_refused_now(tmp_path, shape):
    import http.server
    import threading

    from test_proxy_gate import SixToFour, run_trigger

    posted: list[str] = []

    class Hook(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            posted.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    hook = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hook)
    thread = threading.Thread(target=hook.serve_forever, daemon=True)
    thread.start()
    try:
        with ConnectProxy(route_to="127.0.0.1") as proxy:
            six = SixToFour(proxy.port)
            try:
                value = shape.format(port=proxy.port, six=six.port, zone=zone())
                assert flight._urllib_proxy_unusable(value) is True
                found, stderr, state = run_trigger(tmp_path / "t", f"http://tensorquill-hook.invalid:{hook.server_port}/hook",
                                                   http_proxy=value)
                seen = [line for line in proxy.lines if "tensorquill-hook.invalid" in line]
            finally:
                six.stop()
    finally:
        hook.shutdown()
        hook.server_close()
        thread.join(5)
    words = flight.proxy_unusable_words("http_proxy")
    assert [(delivery["status"], delivery["error"]) for delivery in found["deliveries"]] == [("gave_up", words)], found
    assert [entry["webhook"]["error"] for entry in json.loads(state)["deliveries"]] == [words]
    assert posted == [] and seen == []
    assert "alice" not in json.dumps(found) + stderr + state and "s3cr3t" not in json.dumps(found) + stderr + state


@pytest.mark.parametrize("no_proxy", ["tensorquill-hook.invalid", "*"])
def test_a_proxy_url_urllib_cannot_read_is_not_said_when_no_proxy_keeps_the_webhook_off_it(tmp_path, no_proxy):
    """urllib's ProxyHandler reads the proxy URL (_parse_proxy) before it asks proxy_bypass, so a value it cannot read
    raises "proxy URL with no authority: '<the whole value>'" for a webhook that no_proxy keeps off the proxy too.
    trigger._proxy_of asks proxy_bypass first and so does not refuse such a value: the trigger's line, its kept error
    and its state file hold the user and password. Fails at ea3f1bf6 and at 3797aa9d."""
    from test_proxy_gate import run_trigger

    found, stderr, state = run_trigger(tmp_path / "t", "http://tensorquill-hook.invalid:9/hook",
                                       http_proxy="http:/alice:s3cr3t@127.0.0.1:1", no_proxy=no_proxy)
    for word in ("alice", "s3cr3t"):
        assert word not in json.dumps(found) + stderr + state, (word, found["said"])
    words = flight.proxy_unusable_words("http_proxy")
    assert [delivery["error"] for delivery in found["deliveries"]] == [words]
