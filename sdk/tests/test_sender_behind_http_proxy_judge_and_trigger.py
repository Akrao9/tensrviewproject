"""What the judge's PUTs and the trigger's webhook POST do behind an HTTP proxy: the judge never goes through one, by
design; the trigger goes through the one urllib finds in the environment.

Lane X of the first release's small items (Dec 4, 2026). What was read, on Dec 4, 2026, in the source of the
installed Python 3.12 (urllib/request.py, http/client.py) and of CPython's 3.10 branch on GitHub (Lib/urllib/request.py,
whose getproxies_environment and proxy_bypass_environment are the same): http/client.py reads no environment variable,
so HTTPConnection connects to the host it is given; urllib.request.build_opener adds a ProxyHandler, which takes its
proxies from urllib.request.getproxies() when the opener is built: every <scheme>_proxy variable, in either case, the
lower-case one winning when both are set, and only when none is set the system's settings (SystemConfiguration on macOS,
the registry on Windows). A host is left out when the whole of no_proxy (either case) is "*", or when one of its
entries is the host or a domain above it (matched at a dot: unlike gRPC's, "remote.invalid" does not cover
"tensorquill-remote.invalid"). An http:// URL is sent to the proxy whole, as an absolute-form request; an https:// one
through a CONNECT tunnel.

Measured with pyarrow 26.0.1 and Python 3.12 on an Apple M1 Pro (macOS), Dec 2026, against the real server binary
and the tests' own proxy (connect_proxy.py). The trigger runs in a child process with no proxy variable but the one
the case sets, since its opener reads the environment when the trigger is made. The webhook URLs name a host that
does not resolve ('.invalid'), which the proxy connects to a receiver on loopback.
"""

from __future__ import annotations

import base64
import json
import os
import signal
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

import conftest
import tensorquill
from connect_proxy import PROXY_VARIABLES, ConnectProxy, environment_without_proxies, refused_port

SOURCE = str(Path(tensorquill.__file__).resolve().parents[1])
NAME = "tensorquill-remote.invalid"  # resolves nowhere (RFC 6761): reached only through the proxy
JUDGE_TOKEN = "judge-token-of-the-proxy-tests-0123456789"  # the server wants 32 characters or more

BINARY = Path(os.environ[conftest.SERVER_BIN_ENV]) if os.environ.get(conftest.SERVER_BIN_ENV) \
    else conftest.built_server_binary()


# --- The judge -------------------------------------------------------------------------------------------------------


@pytest.fixture
def intake(tmp_path):
    """A real server with its read API and judge intake on loopback: (store, Flight address, HTTP address)."""
    store = tmp_path / "store"
    env = environment_without_proxies(TENSORQUILL_JUDGE_TOKEN=JUDGE_TOKEN)
    process = subprocess.Popen([str(BINARY), "--listen", "127.0.0.1:0", "--http-listen", "127.0.0.1:0", "--store",
                                str(store)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
    try:
        lines = [process.stdout.readline().strip() for _ in range(2)]
        flight = next(line for line in lines if "listening on" in line).rsplit(" ", 1)[1]
        http = next(line for line in lines if " http on " in line).rsplit(" ", 1)[1]
        yield store, flight, http
    finally:
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(20)
        process.stdout.close()


@pytest.mark.skipif(BINARY is None, reason="tensorquill-server is not built")
def test_the_judge_never_goes_through_a_proxy(intake, monkeypatch):
    """Measured: with every proxy variable, in both cases, set to the proxy, the judge's PUT reaches the server's
    intake directly (the server's own 400 for a body that is no report, so the token went straight to it) and the
    proxy sees nothing. A host the judge cannot resolve itself is not handed to the proxy either: the PUT reads as
    unreachable. This is by design: Judge.put uses http.client so that no proxy setting ever sees the token."""
    from tensorquill.judge import Judge

    store, _, http = intake
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        for name in PROXY_VARIABLES - {"no_proxy", "no_grpc_proxy"}:
            monkeypatch.setenv(name, proxy.url())
            monkeypatch.setenv(name.upper(), proxy.url())
        status, code, _ = Judge(store, http, JUDGE_TOKEN, log=lambda line: None).put(
            "/v1/judge/runs/x/ranks/0/report", b"{}")
        unresolved = Judge(store, f"{NAME}:{http.rsplit(':', 1)[1]}", JUDGE_TOKEN, log=lambda line: None).put(
            "/v1/judge/runs/x/ranks/0/report", b"{}")
        assert proxy.lines == []
    assert (status, code) == (400, "bad_request")
    assert unresolved[:2] == (0, "unreachable")


# --- The trigger -----------------------------------------------------------------------------------------------------

# A watcher with a webhook in a child: one NaN at step 30 fires once; the last line is what the trigger did, as JSON.
TRIGGER = """
import json, sys
from pathlib import Path
from tensorquill.evidence import watch
from tensorquill.trigger import Trigger

source, url = Path(sys.argv[1]), sys.argv[2]
with open(source, "w", encoding="utf-8") as file:
    for step in range(40):
        file.write(json.dumps({"run_id": source.stem.split(".")[0], "rank": 0, "attempt": 1, "step": step,
                               "grad_norm": "nan" if step == 30 else 1.0}) + chr(10))
said = []
trigger = Trigger(webhook=url, attempts=1, log=said.append)
watch(source, interval=0.0, polls=3, trigger=trigger)
trigger.close(wait=5)
print(json.dumps({"deliveries": [delivery["webhook"] for delivery in trigger.deliveries], "said": said}))
"""


class Receiver:
    """A webhook on loopback that answers 200 and keeps the paths posted to it."""

    def __init__(self) -> None:
        self.paths: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.paths.append(self.path)
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_port
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


@pytest.fixture
def receiver():
    started = Receiver()
    yield started
    started.stop()


_RUNS = iter(range(1, 1_000_000))


def fire(tmp_path: Path, url: str, env: dict[str, str]) -> tuple[dict, list[str]]:
    """Run the watcher with its webhook in a child; return the delivery and what the trigger said."""
    source = tmp_path / f"run-{next(_RUNS)}.rank0.jsonl"
    done = subprocess.run([sys.executable, "-c", TRIGGER, str(source), url], cwd=tmp_path,
                          env=environment_without_proxies(SOURCE, **env), capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    found = json.loads(done.stdout.strip().splitlines()[-1])
    (delivery,) = found["deliveries"]
    return delivery, found["said"]


@pytest.mark.parametrize("variable", ["http_proxy", "HTTP_PROXY"])
def test_the_webhook_goes_through_the_proxy_whole_url_and_all(tmp_path, receiver, variable):
    """Measured: urllib reads both cases. An http:// webhook is posted to the proxy as one absolute-form request
    whose line holds the whole URL, its query (often the webhook's secret) included, and the proxy hands it on: the
    delivery is made."""
    url = f"http://{NAME}:{receiver.port}/hooks/tq?token=hook-secret"
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        delivery, _ = fire(tmp_path, url, {variable: proxy.url()})
        assert proxy.lines == [f"POST {url} HTTP/1.1"]
    assert (delivery["status"], delivery["http_status"]) == ("delivered", 200)
    assert receiver.paths == ["/hooks/tq?token=hook-secret"]


def test_an_https_webhook_is_tunnelled_and_the_proxy_sees_only_its_host(tmp_path, receiver):
    """Measured: an https:// webhook goes through a CONNECT to its host and port; the path and query are not in
    anything the proxy reads as a request. (The receiver here speaks no TLS, so this delivery fails at the handshake,
    past the proxy.)"""
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        delivery, _ = fire(tmp_path, f"https://{NAME}:{receiver.port}/hooks/tq?token=hook-secret",
                           {"HTTPS_PROXY": proxy.url()})
        # urllib's CONNECT is HTTP/1.0 on Python 3.10 and HTTP/1.1 on 3.12 (seen in CI on Dec 5, 2026 and locally).
        assert len(proxy.lines) == 1 and proxy.lines[0].rsplit(" ", 1)[0] == f"CONNECT {NAME}:{receiver.port}", proxy.lines
        assert proxy.lines[0].rsplit(" ", 1)[1] in ("HTTP/1.0", "HTTP/1.1")
    assert delivery["status"] == "gave_up"
    assert receiver.paths == []


def test_a_loopback_webhook_goes_through_the_proxy_unless_no_proxy_names_it(tmp_path, receiver):
    """Measured: urllib makes no exception for loopback; NO_PROXY (either case) naming 127.0.0.1 keeps it direct."""
    url = f"http://127.0.0.1:{receiver.port}/hook"
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        through, _ = fire(tmp_path, url, {"HTTP_PROXY": proxy.url()})
        assert proxy.lines == [f"POST {url} HTTP/1.1"]
        around, _ = fire(tmp_path, url, {"HTTP_PROXY": proxy.url(), "NO_PROXY": "127.0.0.1"})
        assert len(proxy.lines) == 1
    assert through["status"] == around["status"] == "delivered"
    assert receiver.paths == ["/hook", "/hook"]


@pytest.mark.parametrize("env", [{"no_proxy": NAME}, {"NO_PROXY": NAME}, {"no_proxy": ".invalid"}, {"no_proxy": "*"},
                                 {"grpc_proxy": "PROXY"}, {"no_grpc_proxy": "x", "grpc_proxy": "PROXY"}],
                         ids=["no_proxy", "NO_PROXY", "no_proxy-domain", "no_proxy-star", "grpc_proxy-only",
                              "grpc-variables-only"])
def test_what_keeps_the_webhook_off_the_proxy(tmp_path, receiver, env):
    """Measured: no_proxy in either case, as a name, a domain or "*", keeps the webhook direct (here: the name does not
    resolve, so the delivery fails and the proxy sees nothing); grpc_proxy is not read by urllib at all (it names a
    proxy for a "grpc" scheme), so with it alone the webhook goes direct."""
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        given = {name: (proxy.url() if value == "PROXY" else value) for name, value in env.items()}
        if "grpc_proxy" not in env:
            given["http_proxy"] = proxy.url()
        delivery, _ = fire(tmp_path, f"http://{NAME}:{receiver.port}/hook", given)
        assert proxy.lines == []
    assert delivery["status"] == "gave_up" and "could not be reached" in delivery["error"]


def test_credentials_in_the_proxy_url_are_sent_and_never_said(tmp_path, receiver):
    """Measured: user:password in the proxy URL, percent-encoded, is sent decoded as Proxy-Authorization: Basic, and
    the trigger's lines do not hold it."""
    with ConnectProxy(route_to="127.0.0.1", credentials="tq-user:p@ss") as proxy:
        delivery, said = fire(tmp_path, f"http://{NAME}:{receiver.port}/hook",
                              {"http_proxy": proxy.url("tq-user:p%40ss")})
        authorization = proxy.requests[0]["headers"].get("proxy-authorization")
    assert authorization == "Basic " + base64.b64encode(b"tq-user:p@ss").decode()
    assert delivery["status"] == "delivered"
    assert not any("p@ss" in line or "p%40ss" in line for line in said)


def test_a_proxy_that_refuses_or_is_down_reads_as_the_webhook_s_own_failure_today(tmp_path, receiver):
    """Measured: a proxy's 403 to an http:// webhook is said as "the webhook at <host> answered HTTP 403", the words a
    403 from the webhook itself gets; a proxy that is down as "the webhook at <host> could not be reached:
    ... Connection refused", the words a webhook that is down gets. Only an https:// webhook's refusal names the
    tunnel, with the proxy's status code and that code's standard phrase alone, since Dec 5, 2026 (urllib's own
    "Tunnel connection failed: 403 <reason>" carries the proxy's reason phrase, which a proxy may fill with the
    credentials it was sent: test_proxy_gate.py)."""
    url = f"http://{NAME}:{receiver.port}/hook"
    with ConnectProxy(route_to="127.0.0.1", refuse=403) as proxy:
        refused, _ = fire(tmp_path, url, {"http_proxy": proxy.url()})
        tunnelled, _ = fire(tmp_path, f"https://{NAME}:{receiver.port}/hook", {"https_proxy": proxy.url()})
    down, _ = fire(tmp_path, url, {"http_proxy": f"http://127.0.0.1:{refused_port()}"})
    assert refused["error"] == f"the webhook at {NAME}:{receiver.port} answered HTTP 403"
    assert tunnelled["error"] == (f"the webhook at {NAME}:{receiver.port} could not be reached: the proxy answered the "
                                  "tunnel with HTTP 403 Forbidden")
    assert down["error"].startswith(f"the webhook at {NAME}:{receiver.port} could not be reached: ")
    assert "Connection refused" in down["error"] and "proxy" not in down["error"]


TRIGGER_PROXY_NAMED = (
    "recommended, not made (trigger.py, Trigger._post): when urllib sends the webhook through a proxy "
    "(urllib.request.getproxies() names one for the URL's scheme and urllib.request.proxy_bypass(host) is false, read "
    "when the trigger is made, as its opener reads them), a failure says so, e.g. 'the webhook at <host> answered HTTP "
    "403 through the proxy at <proxy host:port>' and 'could not be reached through the proxy at <proxy host:port>: "
    "...', with the proxy's credentials left out")


@pytest.mark.xfail(strict=True, reason=TRIGGER_PROXY_NAMED)
def test_a_webhook_failure_through_a_proxy_says_the_proxy(tmp_path, receiver):
    """What is recommended: a failure of a webhook sent through a proxy names the proxy, so a refusal or an outage of
    the proxy is not read as the webhook's. Fails today (see the test above)."""
    url = f"http://{NAME}:{receiver.port}/hook"
    with ConnectProxy(route_to="127.0.0.1", refuse=403) as proxy:
        refused, _ = fire(tmp_path, url, {"http_proxy": proxy.url()})
        address = proxy.address
    dead = refused_port()
    down, _ = fire(tmp_path, url, {"http_proxy": f"http://127.0.0.1:{dead}"})
    assert "proxy" in refused["error"] and address in refused["error"]
    assert "proxy" in down["error"] and f"127.0.0.1:{dead}" in down["error"]
