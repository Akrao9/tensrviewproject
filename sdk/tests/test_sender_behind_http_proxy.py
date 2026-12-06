"""What the sender and the heartbeat do behind an HTTP proxy: which variables send them through it, which keep them off
it, what reaches the server and what the user is told when the proxy is the problem.

Lane X of the first release's small items (Dec 4, 2026). The sender is pyarrow's Flight client, which is gRPC's C core.
What was read, on Dec 4, 2026: gRPC's own source at the tag the installed pyarrow carries
(src/core/handshaker/http_connect/http_proxy_mapper.cc and doc/core/default_http_proxy_mapper.md at grpc v1.81.1, on
github.com/grpc/grpc): the proxy comes from the channel argument grpc.http_proxy, else the environment variables
grpc_proxy, https_proxy, http_proxy, in that order, the first that is set winning (an empty one means no proxy); only
an http:// proxy URL is taken; user:password in it is sent as Proxy-Authorization: Basic; the exceptions come from
no_grpc_proxy, else no_proxy (the first set wins, whole), each entry matched as a suffix of the endpoint's host as
written, or as a CIDR block against an address written as one; the channel argument grpc.enable_http_proxy=0 turns all
of it off for one channel. The names are read in lower case only (getenv). Every channel goes through the proxy with an
HTTP CONNECT, cleartext or TLS alike; gRPC makes no exception for loopback, so since Dec 5, 2026 the sender and the
heartbeat turn the proxy off (grpc.enable_http_proxy=0) for an endpoint whose host is loopback as written, and, for
any endpoint, for a proxy value gRPC's URI parser refuses (gRPC goes direct for one anyway;
test_proxy_values_grpc_refuses.py). The installed pyarrow 26.0.1 carries gRPC 1.81.1 (its
libarrow_flight names the folder v1.81.1 of its build).

What each test here measured is in its docstring; all of it was run with that pyarrow on an Apple M1 Pro (macOS),
Dec 2026, against the real server binary and a proxy of the tests' own (connect_proxy.py). Each sender runs in a child
process, so the variables are in place before gRPC starts, and the child starts from an environment with no proxy
variable at all. The endpoints name a host that does not resolve ('.invalid'), which the proxy connects to the server
on loopback: a stream that reached the server through it went through the proxy, and one that went direct fails to
resolve the name, with nothing stored; the loopback endpoints show the proxy is passed over (the proxy sees no request
and every row is stored). Assertions hold outcomes and short fragments of gRPC's text, not whole sentences of the
sender's.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

import conftest
from connect_proxy import ConnectProxy, environment_without_proxies, refused_port

pytest.importorskip("pyarrow.flight")
import pyarrow.parquet as pq  # noqa: E402

import tensorquill  # noqa: E402

BINARY = Path(os.environ[conftest.SERVER_BIN_ENV]) if os.environ.get(conftest.SERVER_BIN_ENV) \
    else conftest.built_server_binary()
pytestmark = pytest.mark.skipif(BINARY is None, reason="tensorquill-server is not built")

SOURCE = str(Path(tensorquill.__file__).resolve().parents[1])  # the src folder of the package under test
NAME = "tensorquill-remote.invalid"  # resolves nowhere (RFC 6761): reached only through the proxy
TEST_NET = "192.0.2.10"  # TEST-NET-1 (RFC 5737): an address written as one, reached only through the proxy
TOKEN = "tq-proxy-test-token-7f3a"
STEPS = 50

# One rank's sender, or heartbeat, in a child: the last line it prints is what it found, as JSON.
CHILD = """
import json, os, sys, time
from tensorquill.flight import FlightSender, Heartbeat

mode, path, endpoint, run_id, timeout, idle = sys.argv[1:7]
if mode == "send":
    sender = FlightSender(path, endpoint, run_id, 0, backoff_cap=0.5)
    ok = sender.close(float(timeout))
    found = {"ok": ok}
elif mode == "tail":
    # A live sender on a file that goes quiet for idle seconds once all of it is confirmed, then grows again.
    sender = FlightSender(path, endpoint, run_id, 0, backoff_cap=0.5)
    size, start = os.path.getsize(path), time.monotonic()
    while sender.acked_offset < size and time.monotonic() - start < 20:
        time.sleep(0.05)
    first = sender.acked_offset == size
    time.sleep(float(idle))
    with open(path, "a", encoding="utf-8") as file:
        for step in range(%(steps)d, 2 * %(steps)d):
            file.write(json.dumps({"schema_version": 1, "run_id": run_id, "rank": 0, "step": step, "ts": 1.0,
                                   "grad_norm": 0.5}) + chr(10))
    ok = sender.close(float(timeout))
    found = {"ok": ok, "first_confirmed": first}
elif mode == "pair":
    # As tensorquill.init with endpoint= starts them: the heartbeat first, the stream once a beat was tried.
    heartbeat = Heartbeat(endpoint, run_id, 0, interval=0.3, stack_seconds=None)
    sender = FlightSender(path, endpoint, run_id, 0, backoff_cap=0.5, hold=heartbeat.first_sent)
    heartbeat.first_sent.wait(5)  # the first beat waits for a session's counter, 2 s at most; there is none here
    ok = sender.close(float(timeout))
    time.sleep(1.0)
    found = {"ok": ok, "beats": heartbeat.sent, "beat_error": str(heartbeat.last_error) if heartbeat.last_error else None}
    heartbeat.close()
else:  # heartbeat
    heartbeat = Heartbeat(endpoint, run_id, 0, interval=0.3, stack_seconds=None)
    heartbeat.first_sent.wait(5)
    time.sleep(1.5)
    found = {"beats": heartbeat.sent, "beat_error": str(heartbeat.last_error) if heartbeat.last_error else None}
    heartbeat.close()
if mode != "heartbeat":
    found.update(error_type=type(sender.last_error).__name__ if sender.last_error is not None else None,
                 error=str(sender.last_error) if sender.last_error is not None else None,
                 stream_end=sender.last_stream_end)
print(json.dumps(found))
""" % {"steps": STEPS}


class Server:
    def __init__(self, store: Path, *extra: str) -> None:
        env = {**environment_without_proxies(), "TENSORQUILL_TOKEN": TOKEN}
        self.process = subprocess.Popen([str(BINARY), "--listen", "127.0.0.1:0", "--store", str(store), *extra],
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
        line = self.process.stdout.readline()  # "tensorquill-server listening on 127.0.0.1:PORT"
        self.port = int(line.rsplit(":", 1)[1])
        self.store = store

    def stop(self) -> None:
        self.process.send_signal(signal.SIGTERM)
        try:
            self.process.wait(20)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(20)
        self.process.stdout.close()

    def steps(self, run_id: str) -> list[int]:
        parts = sorted((self.store / "runs" / run_id).glob("rank=0/attempt=*/part-*.parquet"))
        return sorted(step for part in parts for step in pq.read_table(part, partitioning=None).column("step").to_pylist())


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    started = Server(tmp_path_factory.mktemp("proxy-store"))
    yield started
    started.stop()


@pytest.fixture(scope="module")
def tls_server(tmp_path_factory):
    if shutil.which("openssl") is None:
        pytest.skip("needs openssl to make a certificate")
    folder = tmp_path_factory.mktemp("proxy-tls")
    cert, key, conf = folder / "cert.pem", folder / "key.pem", folder / "openssl.cnf"
    conf.write_text("[req]\ndistinguished_name=dn\nx509_extensions=san\nprompt=no\n[dn]\nCN=localhost\n"
                    f"[san]\nsubjectAltName=DNS:{NAME},DNS:localhost,IP:127.0.0.1\n", encoding="utf-8")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(cert),
                    "-days", "1", "-config", str(conf)], check=True, capture_output=True)
    started = Server(folder / "store", "--tls-cert", str(cert), "--tls-key", str(key))
    started.cert = cert
    yield started
    started.stop()


_RUNS = iter(range(1, 1_000_000))


def run_child(tmp_path: Path, endpoint: str, env: dict[str, str], mode: str = "send", timeout: float = 3.0,
              idle: float = 0.0) -> tuple[dict, str, str]:
    """Write one rank's file of STEPS steps, run the child on it, and return what it found, its stderr and the run ID."""
    run_id = f"run-{next(_RUNS)}"
    path = tmp_path / f"{run_id}.rank0.jsonl"
    with open(path, "w", encoding="utf-8") as file:
        for step in range(STEPS):
            file.write(json.dumps({"schema_version": 1, "run_id": run_id, "rank": 0, "step": step, "ts": 1.0,
                                   "grad_norm": 0.5}) + "\n")
    child_env = environment_without_proxies(SOURCE, TENSORQUILL_TOKEN=TOKEN, **env)
    done = subprocess.run([sys.executable, "-c", CHILD, mode, str(path), endpoint, run_id, str(timeout), str(idle)],
                          cwd=tmp_path, env=child_env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1]), done.stderr, run_id


def connects(proxy: ConnectProxy, host: str, port: int) -> int:
    """How many requests the proxy saw, each of them a CONNECT to host:port (anything else fails the test)."""
    lines = proxy.lines
    assert all(line == f"CONNECT {host}:{port} HTTP/1.1" for line in lines), lines
    return len(lines)


def told(stderr: str, tmp_path: Path) -> list[str]:
    """The lines the SDK itself wrote ("tensorquill: ...", a warning's line among them), without gRPC's own log, and
    with the test's folder cut out of them (it is named for the test, and the test names hold "proxy")."""
    return [line.replace(str(tmp_path), "<tmp>") for line in stderr.splitlines() if "tensorquill:" in line]


# --- Through the proxy -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("variable", ["https_proxy", "http_proxy", "grpc_proxy"])
def test_each_lower_case_proxy_variable_sends_the_stream_through_a_connect_tunnel(tmp_path, server, variable):
    """Measured: each of the three names gRPC reads sends the stream through the proxy as one CONNECT to the endpoint's
    host and port as written, every row arrives and close() says True. The endpoint is cleartext grpc://, so the token
    crossed the proxy readable: its bytes are in what the client sent into the tunnel (HPACK sent it as a plain
    literal). The cleartext warning the SDK gives for a token beyond loopback is said, and names no proxy."""
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        found, stderr, run_id = run_child(tmp_path, f"grpc://{NAME}:{server.port}", {variable: proxy.url()})
        assert connects(proxy, NAME, server.port) == 1
        assert TOKEN.encode() in bytes(proxy.client_bytes)
    assert found["ok"] is True
    assert server.steps(run_id) == list(range(STEPS))
    assert any("in cleartext" in line and "proxy" not in line for line in told(stderr, tmp_path))


@pytest.mark.skipif(os.name == "nt", reason="environment names are not case-sensitive on Windows")
@pytest.mark.parametrize("variable", ["HTTPS_PROXY", "HTTP_PROXY", "GRPC_PROXY"])
def test_the_upper_case_names_are_not_read_by_the_sender(tmp_path, server, variable):
    """Measured: gRPC reads the lower-case names only, so with only an upper-case one set the sender goes direct (here:
    the name does not resolve, nothing is stored) and the proxy sees nothing. urllib, which the trigger uses, reads
    both cases (test_sender_behind_http_proxy_judge_and_trigger.py)."""
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        found, _, run_id = run_child(tmp_path, f"grpc://{NAME}:{server.port}", {variable: proxy.url()}, timeout=2.0)
        assert proxy.lines == []
    assert found["ok"] is False
    assert server.steps(run_id) == []


def test_a_tls_endpoint_goes_through_the_tunnel_and_the_proxy_never_sees_the_token(tmp_path, tls_server):
    """Measured: grpcs:// is tunnelled the same way (one CONNECT), TLS runs end to end inside it with the certificate
    checked against the endpoint's name (the certificate names that host alone), every row arrives, and the token is
    not in anything the proxy saw."""
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        found, stderr, run_id = run_child(tmp_path, f"grpcs://{NAME}:{tls_server.port}",
                                          {"https_proxy": proxy.url(), "TENSORQUILL_TLS_CA": str(tls_server.cert)})
        assert connects(proxy, NAME, tls_server.port) == 1
        assert TOKEN.encode() not in bytes(proxy.client_bytes)
    assert found["ok"] is True, (found, stderr)
    assert tls_server.steps(run_id) == list(range(STEPS))


# --- Around the proxy ----------------------------------------------------------------------------------------------

THROUGH, AROUND = "through", "around"


@pytest.mark.parametrize("host, env, way", [
    # no_proxy is matched as a suffix of the host as written: a whole name, a domain, and even part of a label.
    (NAME, {"no_proxy": NAME}, AROUND),
    (NAME, {"no_proxy": ".invalid"}, AROUND),
    (NAME, {"no_proxy": "remote.invalid"}, AROUND),
    (NAME, {"no_proxy": "other.example, " + NAME}, AROUND),
    (NAME, {"no_grpc_proxy": NAME}, AROUND),
    # no_grpc_proxy, when set, is the whole list: no_proxy is not read at all.
    (NAME, {"no_grpc_proxy": "other.example", "no_proxy": NAME}, THROUGH),
    # Upper case is not read; "*" is no wildcard here (curl's and urllib's is).
    (NAME, {"NO_PROXY": NAME}, THROUGH),
    (NAME, {"no_proxy": "*"}, THROUGH),
    # A CIDR block matches an address written as one.
    (TEST_NET, {"no_proxy": "192.0.2.0/24"}, AROUND),
    (TEST_NET, {}, THROUGH),
    # An empty grpc_proxy wins over https_proxy and means no proxy, for gRPC only.
    (NAME, {"grpc_proxy": ""}, AROUND),
])
def test_what_keeps_the_stream_off_the_proxy(tmp_path, server, host, env, way):
    """Measured, with https_proxy set to the proxy in every case. Through: one CONNECT, every row stored. Around: the
    proxy saw nothing and nothing was stored, the sender having tried the endpoint itself (a name that does not resolve,
    an address no route reaches)."""
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        found, _, run_id = run_child(tmp_path, f"grpc://{host}:{server.port}", {"https_proxy": proxy.url(), **env},
                                     timeout=3.0 if way == THROUGH else 2.0)
        seen = connects(proxy, host, server.port)
    if way == THROUGH:
        assert (seen, found["ok"], server.steps(run_id)) == (1, True, list(range(STEPS)))
    else:
        assert (seen, found["ok"], server.steps(run_id)) == (0, False, [])


@pytest.mark.parametrize("value, grpc_says", [("{address}", False), ("https://{address}", True),
                                              ("socks5://{address}", True)], ids=["no-scheme", "https", "socks5"])
def test_a_proxy_url_that_is_not_http_is_passed_over(tmp_path, server, value, grpc_says):
    """Measured: gRPC takes only an http:// proxy URL. One without a scheme, or with https:// or socks5://, is passed
    over and the stream goes direct, and the SDK says nothing about it. For https:// and socks5:// gRPC writes one
    error line of its own to stderr ("'https' scheme not supported in proxy URI"), which names the scheme alone. A
    value with no scheme gRPC's URI parser refuses ("127.0.0.1:port" reads as a scheme that starts with a digit), and
    gRPC would write the whole value in its line ("cannot parse value of 'http_proxy' env var ... from uri '...'"):
    since Dec 5, 2026 the sender turns the proxy off for such a value (flight._proxy_channel_options), which changes
    no route, and gRPC writes no line."""
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        found, stderr, run_id = run_child(tmp_path, f"grpc://{NAME}:{server.port}",
                                          {"https_proxy": value.format(address=proxy.address)}, timeout=2.0)
        assert proxy.lines == []
    assert (found["ok"], server.steps(run_id)) == (False, [])
    assert ("http_proxy_mapper" in stderr) is grpc_says
    assert not any("proxy" in line for line in told(stderr, tmp_path))


@pytest.mark.parametrize("env", [{"no_proxy": "127.0.0.1,localhost"}, {"no_grpc_proxy": "127.0.0.1,localhost"}],
                         ids=["no_proxy", "no_grpc_proxy"])
def test_no_proxy_keeps_a_loopback_endpoint_direct(tmp_path, server, env):
    """Measured: 127.0.0.1 (and localhost) named in the lower-case no_proxy or no_grpc_proxy keeps a loopback endpoint
    direct too, as it did before Dec 5, 2026, when that was the only way around the proxy for a server on this host
    (the sender now keeps every loopback endpoint off the proxy; the test below). Every row arrives and the proxy sees
    nothing."""
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        found, _, run_id = run_child(tmp_path, f"grpc://127.0.0.1:{server.port}", {"https_proxy": proxy.url(), **env})
        assert proxy.lines == []
    assert (found["ok"], server.steps(run_id)) == (True, list(range(STEPS)))


# --- Loopback --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
@pytest.mark.parametrize("mode", ["send", "heartbeat"])
def test_a_loopback_endpoint_never_goes_through_a_proxy(tmp_path, server, mode, host):
    """Measured: a server on loopback is this host's, and no proxy on another host can reach it, so a stream or
    heartbeat to an endpoint whose host is loopback as written (127.0.0.1, localhost) goes direct whatever the proxy
    variables say: the sender and the heartbeat give gRPC grpc.enable_http_proxy=0 for such a host (since Dec 5, 2026;
    flight._proxy_channel_options). The proxy sees nothing, every row arrives and the beats are taken. Before, gRPC sent
    a loopback stream to the proxy as a CONNECT, its token readable in it on a cleartext endpoint."""
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        found, _, run_id = run_child(tmp_path, f"grpc://{host}:{server.port}",
                                     {"https_proxy": proxy.url(), "http_proxy": proxy.url(), "grpc_proxy": proxy.url()},
                                     mode=mode)
        assert proxy.lines == []
    if mode == "send":
        assert (found["ok"], server.steps(run_id)) == (True, list(range(STEPS)))
    else:
        assert found["beats"] >= 1 and found["beat_error"] is None


# --- Credentials -----------------------------------------------------------------------------------------------------


def test_credentials_in_the_proxy_url_are_sent_decoded_and_never_said(tmp_path, server):
    """Measured: user:password in the proxy URL, percent-encoded as a URL needs ('@' as %40, a space as %20), is sent
    decoded as Proxy-Authorization: Basic on the CONNECT, and the stream goes through. The password is in nothing the
    child printed."""
    with ConnectProxy(route_to="127.0.0.1", credentials="tq-user:p@ss word") as proxy:
        found, stderr, run_id = run_child(tmp_path, f"grpc://{NAME}:{server.port}",
                                          {"https_proxy": proxy.url("tq-user:p%40ss%20word")})
        assert connects(proxy, NAME, server.port) == 1
        authorization = proxy.requests[0]["headers"].get("proxy-authorization")
    assert authorization == "Basic " + base64.b64encode(b"tq-user:p@ss word").decode()
    assert (found["ok"], server.steps(run_id)) == (True, list(range(STEPS)))
    assert "p@ss" not in stderr and "p%40ss" not in stderr and "p@ss" not in json.dumps(found)


@pytest.mark.parametrize("userinfo", [None, "tq-user:wrong-secret"], ids=["none", "wrong"])
def test_a_proxy_that_demands_credentials_is_named_by_its_407_and_nothing_is_stored(tmp_path, server, userinfo):
    """Measured: with no credentials, or wrong ones, the proxy answers 407 to every CONNECT; the sender keeps retrying
    at its backoff, stores nothing, close() says False, and its error carries gRPC's "HTTP proxy returned response
    code 407" with the proxy's address. A wrong password is in nothing said."""
    with ConnectProxy(route_to="127.0.0.1", credentials="tq-user:right-secret") as proxy:
        found, stderr, run_id = run_child(tmp_path, f"grpc://{NAME}:{server.port}",
                                          {"https_proxy": proxy.url(userinfo)})
        assert connects(proxy, NAME, server.port) >= 2  # retried
    assert (found["ok"], server.steps(run_id)) == (False, [])
    assert "HTTP proxy returned response code 407" in found["error"] and proxy.address in found["error"]
    assert found["stream_end"]["grpc_status"] == "UNAVAILABLE"
    assert "wrong-secret" not in stderr and "wrong-secret" not in json.dumps(found)


# --- When the proxy is the problem ----------------------------------------------------------------------------------


def test_a_proxy_that_refuses_the_tunnel_is_named_by_its_status_and_nothing_is_stored(tmp_path, server):
    """Measured: a 403 to the CONNECT fails the stream as UNAVAILABLE with gRPC's "HTTP proxy returned response code
    403" and the proxy's address in the sender's error and in close()'s line; gRPC also logs its own line
    ("HTTP proxy handshake with ... failed"). Nothing is stored and close() says False. The sender treats it as an
    outage and retries at its backoff."""
    with ConnectProxy(route_to="127.0.0.1", refuse=403) as proxy:
        found, stderr, run_id = run_child(tmp_path, f"grpc://{NAME}:{server.port}", {"https_proxy": proxy.url()})
        assert connects(proxy, NAME, server.port) >= 2
    assert (found["ok"], server.steps(run_id)) == (False, [])
    assert found["error_type"] == "FlightUnavailableError"
    assert "HTTP proxy returned response code 403" in found["error"]
    assert any("response code 403" in line for line in told(stderr, tmp_path))


def test_a_proxy_whose_server_is_down_answers_502_and_the_sender_says_so(tmp_path, server):
    """Measured: the proxy is up and the server behind it is not (nothing listens at the endpoint's port): the proxy's
    502 comes back as "HTTP proxy returned response code 502", which tells it from a proxy that is down."""
    down = refused_port()
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        found, _, run_id = run_child(tmp_path, f"grpc://{NAME}:{down}", {"https_proxy": proxy.url()}, timeout=2.0)
        assert connects(proxy, NAME, down) >= 1
    assert found["ok"] is False
    assert "HTTP proxy returned response code 502" in found["error"]


def test_a_proxy_that_is_not_listening_reads_as_a_refused_connection_to_its_address(tmp_path, server):
    """Measured: nothing listens at the proxy's address. The sender's error is gRPC's "Failed to connect to remote
    host: Connection refused" naming the proxy's address, not the endpoint's; the SDK's line names the endpoint, so
    it reads as the server being down unless the reader notices the other address. Nothing is stored."""
    dead = refused_port()
    found, stderr, run_id = run_child(tmp_path, f"grpc://{NAME}:{server.port}",
                                      {"https_proxy": f"http://127.0.0.1:{dead}"}, timeout=2.0)
    assert (found["ok"], server.steps(run_id)) == (False, [])
    assert "Connection refused" in found["error"] and f"127.0.0.1:{dead}" in found["error"]
    assert NAME not in found["error"]


def test_the_sender_says_when_the_proxy_is_the_one_that_failed(tmp_path, server):
    """A user whose proxy is down is told the stream goes through a proxy, which variable named it and its host and
    port, not only an address they may not recognise (since Dec 5, 2026: `flight.proxy_named`, whose reading of the
    variables `test_proxy_named_in_the_outage_line.py` holds against the cases measured in this file). The line says
    the failure may be the proxy's; it does not say it is."""
    dead = refused_port()
    _, stderr, _ = run_child(tmp_path, f"grpc://{NAME}:{server.port}", {"https_proxy": f"http://127.0.0.1:{dead}"},
                             timeout=2.0)
    lines = [line for line in told(stderr, tmp_path) if "https_proxy" in line]
    assert lines and all("HTTP proxy named by https_proxy" in line and "may be the proxy's" in line for line in lines)


@pytest.mark.parametrize("url", ["http://alice:s3cr3t@127.0.0.1:{port}", "http://alice:s3/cr3t@127.0.0.1:{port}",
                                 "http://alice:s3?cr3t@127.0.0.1:{port}", "http://alice:s3#cr3t@127.0.0.1:{port}",
                                 "http://127.0.0.1:{port}/?key=s3cr3t#s3cr3t"])
def test_no_part_of_the_proxys_url_reaches_standard_error(tmp_path, server, url):
    """Dummy credentials in the proxy variable, in each place a URL can hold them, behind a proxy that is down: no
    line the sender prints holds the user, the password or a part of either. The sentence names the variable only
    (it named the host and port at b583cce2, and with a "/" in the password that was the user and the start of the
    password, shown on Dec 5, 2026 before the commit reached main). gRPC's own error says "errors resolving alice:s3"
    for a URL with a raw "/", "?" or "#" in the password: since Dec 5, 2026 nothing is cut, and the sender opens no
    connection for such a value and says its own sentence, which names the variable only
    (`flight._grpc_proxy_unusable`, test_proxy_gate.py)."""
    _, stderr, _ = run_child(tmp_path, f"grpc://{NAME}:{server.port}", {"https_proxy": url.format(port=refused_port())},
                             timeout=2.0)
    assert "tensorquill:" in stderr
    assert not any(piece in stderr for piece in ("alice", "s3", "cr3t")), stderr


def test_a_stream_that_goes_direct_names_no_proxy_in_its_outage_line(tmp_path, server):
    """With no proxy variable set and nothing listening, the lines are as before and hold no word of a proxy; nor do
    they for a loopback endpoint with a proxy variable set, which this SDK never sends through one."""
    for env in ({}, {"https_proxy": f"http://127.0.0.1:{refused_port()}"}):
        _, stderr, _ = run_child(tmp_path, f"grpc://127.0.0.1:{refused_port()}", env, timeout=2.0)
        lines = told(stderr, tmp_path)
        assert any("not confirmed" in line for line in lines), lines
        assert not any("proxy" in line.lower() for line in lines), lines


def test_a_tunnel_the_proxy_closes_when_quiet_is_opened_again_and_nothing_is_lost(tmp_path, server):
    """Measured: the proxy closes a tunnel once 2 s pass with no byte either way (an idle timeout, as many proxies
    have, far shorter here). The sender's stream ends ("Stream removed (Socket closed)", UNAVAILABLE), it says once
    that streaming is failing, opens a new tunnel at its backoff (again and again while the file stays quiet), and
    when the file grows every row arrives and close() says True. gRPC's own keepalive (30 s) does not stop a shorter
    idle timeout."""
    with ConnectProxy(route_to="127.0.0.1", idle_close=2.0) as proxy:
        found, stderr, run_id = run_child(tmp_path, f"grpc://{NAME}:{server.port}", {"https_proxy": proxy.url()},
                                          mode="tail", timeout=15.0, idle=4.5)
        assert connects(proxy, NAME, server.port) >= 2
        assert proxy.closed_idle >= 1
    assert found["first_confirmed"] is True
    assert found["ok"] is True
    assert server.steps(run_id) == list(range(2 * STEPS))
    assert found["stream_end"]["grpc_status"] == "UNAVAILABLE"


# --- The heartbeat ---------------------------------------------------------------------------------------------------


def test_the_heartbeat_takes_its_own_tunnel_and_is_taken(tmp_path, server):
    """Measured: the heartbeat is a second Flight client and goes through the proxy the same way, on a tunnel of its
    own: a rank started as init starts it shows two CONNECTs, its beats are taken and its rows stored."""
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        found, _, run_id = run_child(tmp_path, f"grpc://{NAME}:{server.port}", {"https_proxy": proxy.url()},
                                     mode="pair")
        seen = connects(proxy, NAME, server.port)
    assert (found["ok"], server.steps(run_id)) == (True, list(range(STEPS))), found
    assert found["beats"] >= 1 and found["beat_error"] is None, found
    assert seen >= 2, (seen, found)


def test_a_heartbeat_the_proxy_refuses_keeps_the_proxy_s_words_as_its_error(tmp_path, server):
    """Measured: with the proxy answering 403, no beat is taken and the heartbeat's last_error carries "HTTP proxy
    returned response code 403"; it retries at its interval and says nothing (only a connection closed at once is said
    by the heartbeat)."""
    with ConnectProxy(route_to="127.0.0.1", refuse=403) as proxy:
        found, stderr, _ = run_child(tmp_path, f"grpc://{NAME}:{server.port}", {"https_proxy": proxy.url()},
                                     mode="heartbeat")
        assert connects(proxy, NAME, server.port) >= 2
    assert found["beats"] == 0
    assert "HTTP proxy returned response code 403" in found["beat_error"]
    assert not any("heartbeat" in line for line in told(stderr, tmp_path))
