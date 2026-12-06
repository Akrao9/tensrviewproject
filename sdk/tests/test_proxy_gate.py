"""The proxy gate (round 2 of lane X2 of the first release's fixes, Dec 5, 2026): the SDK makes no connection through a
proxy variable whose host, after a user part, is not a plain host:port, and says one sentence of its own that names
the variable only; with a plain host nothing is cut, since neither gRPC nor urllib prints a user or password then.

What is held here, with dummy credentials, against pyarrow 26.0.1 (gRPC 1.81.1) and Python 3.12 on an Apple M1 Pro,
Dec 5, 2026, through the tests' own proxy (connect_proxy.py) and the debug server binary:

- what a plain host:port is (flight._plain_host), and which values each library's gate refuses (gRPC's in
  flight._grpc_proxy_unusable, urllib's in flight._urllib_proxy_unusable, one gate a library: urllib reaches the
  proxy with a raw "/", "?" or "#" in a password, gRPC does not);
- honest proxy URLs as they are used (hosts with ports, a trailing slash, the scheme in either case, IPv6 literals,
  user:password with percent-encoded reserved characters): each still goes through the proxy and every row is
  stored, the decoded user and password in its Proxy-Authorization header;
- no route changes: of 58 structured values the gate refuses, a bare client of either library, with no option of the
  SDK's, reached the proxy with none, but for the one class the gRPC gate refuses on purpose (an "@" after the
  proxy's address, as in a path, which cannot be told from a password with a raw "/", "?" or "#");
- what a refused value does: the sender and the heartbeat stop as for a refused run ID, said once, close() False,
  the local file whole and sent by the send command once the variable is right; the send command exits 1 with the
  sentence; the trigger posts nothing and keeps the sentence alone;
- with a plain host, a proxy that echoes the credentials it was sent in its status line, headers or body (407, 403,
  302, 502, a status line that is not HTTP) puts none of them in what the sender, the heartbeat or the trigger keep
  or say: gRPC keeps only "HTTP proxy returned response code N" or the parser's "Expected 'H'", and the trigger keeps
  a proxy's answer as its code and that code's standard phrase only;
- under python -W error with GRPC_TRACE set, the trace warning is logged and nothing raises; no exception reaches
  threading.excepthook from the sender's or the heartbeat's thread.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
import threading
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import tensorquill
from connect_proxy import ConnectProxy, environment_without_proxies, refused_port
from tensorquill import flight

SOURCE = str(Path(tensorquill.__file__).resolve().parents[1])
NAME = "tensorquill-remote.invalid"  # resolves nowhere: reached only through a proxy
WORDS = ("alice", "s3cr3t", "kw9d", base64.b64encode(b"alice:s3cr3t").decode())


def side_by_side(work, items):
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(work, items))


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    pytest.importorskip("pyarrow.flight")
    from test_sender_behind_http_proxy import BINARY, Server

    if BINARY is None:
        pytest.skip("tensorquill-server is not built")
    started = Server(tmp_path_factory.mktemp("gate-store"))
    yield started
    started.stop()


# --- What a plain host:port is ------------------------------------------------------------------------------------


@pytest.mark.parametrize("text, plain", [
    ("proxy", True), ("proxy.corp.example", True), ("proxy.corp.example.", True), ("PROXY-1.Example:8080", True),
    ("10.0.0.1", True), ("10.0.0.1:3128", True), ("[::1]", True), ("[::1]:3128", True), ("[2001:db8::1]:3128", True),
    ("", False), ("alice:s3cr3t", False), ("proxy:", False), ("proxy:80x", False), ("pro xy:1", False),
    ("proxy_1:3128", False), ("[::1", False), ("::1:3128", False), ("proxy:3128/x", False), ("a@b:1", False),
    ("%41:1", False), ("a..b:1", False), (".proxy:1", False), ("proxy:1:2", False), ("[proxy]:1", False),
])
def test_what_a_plain_host_and_port_is(text, plain):
    """A DNS name of letters, digits and hyphens in labels joined by dots (an IPv4 address among them, a final dot
    allowed), or an IPv6 address in brackets, and an optional ":" and port of digits."""
    assert flight._plain_host(text) is plain


# --- Which values each gate refuses -------------------------------------------------------------------------------

GRPC_REFUSED = [
    "http://alice:s3/cr3t@127.0.0.1:1", "http://alice:s3?cr3t@127.0.0.1:1", "http://alice:s3#cr3t@127.0.0.1:1",
    "http://alice:s3@cr/3t@127.0.0.1:1", "http://alice@corp:s3/cr3t@127.0.0.1:1", "http://alice:s3cr3t%40127.0.0.1:1",
    "http://alice:s3cr3t%2540127.0.0.1:1", "http://alice:s3%2563r3t/kw9d@127.0.0.1:1",
    "http://alice:s3cr3t%23%40127.0.0.1:1", "http://alice:s3cr3t%3F%40127.0.0.1:1",
    "http://alice:s3cr3t/kw9d%40127.0.0.1:1", "http://alice:s3cr3t%23%5E%40127.0.0.1:1",
    "http://alice:s3cr3t@kw 9dd/x@127.0.0.1:1", "http://alice:s3cr3t@127.0.0.1:1/x@y", "HTTP://alice:s3/cr3t@p:1",
    "http://alice:s3cr3t@pro%78y:1", "http://alice:s3cr3t@proxy:3128x",
]
GRPC_TAKEN = [
    "http://127.0.0.1:3128", "http://proxy.corp.example:3128/", "HTTP://proxy:3128", "http://[::1]:3128",
    "http://alice:s3cr3t@proxy.corp.example:3128", "http://alice:p%40ss%20word@proxy:3128",
    "http://alice:s3%2Fcr3t%3F%23@proxy:3128", "http://alice%40corp:s3cr3t@proxy:3128", "http://alice@proxy:3128",
    "http://:s3cr3t@proxy:3128", "http://alice:s3%2540cr3t@proxy:3128", "http://alice:s3cr3t@[2001:db8::1]:3128/",
    # Not the gate's: gRPC's parser refuses these (the channel turns the proxy off), or does not take the scheme.
    "alice_x:s3cr3t@127.0.0.1:1", "http://alice:s3cr3t?kw 9d@127.0.0.1:1", "https://alice:s3/cr3t@127.0.0.1:1",
    "socks5://alice:s3/cr3t@127.0.0.1:1", "", "http://pro%78y:1", "http://proxy_1:3128",
    "http:///alice:s3cr3t@127.0.0.1:1",  # an empty authority: gRPC logs "Error: OK" and goes direct, so nothing to refuse
]


@pytest.mark.parametrize("value", GRPC_REFUSED)
def test_the_grpc_gate_refuses(value):
    assert flight._grpc_proxy_unusable(f"grpc://{NAME}:1", {"https_proxy": value}) == "https_proxy"


@pytest.mark.parametrize("value", GRPC_TAKEN)
def test_the_grpc_gate_takes(value):
    """A value with no user part is never refused, whatever its host; "pro%78y" with no "@" decoded is gRPC's own."""
    assert flight._grpc_proxy_unusable(f"grpc://{NAME}:1", {"https_proxy": value}) is None


def test_the_grpc_gate_is_only_for_the_variable_grpc_uses_for_the_endpoint():
    bad = "http://alice:s3/cr3t@127.0.0.1:1"
    for env in ({"https_proxy": bad, "no_proxy": NAME}, {"https_proxy": bad, "no_grpc_proxy": ".invalid"},
                {"grpc_proxy": "http://127.0.0.1:1", "https_proxy": bad}, {"grpc_proxy": "", "https_proxy": bad},
                {"HTTPS_PROXY": bad}, {"http_proxy": bad, "https_proxy": "http://127.0.0.1:1"}):
        assert flight._grpc_proxy_unusable(f"grpc://{NAME}:1", env) is None, env
    assert flight._grpc_proxy_unusable("grpc://127.0.0.1:1", {"https_proxy": bad}) is None  # loopback: never proxied
    assert flight._grpc_proxy_unusable(f"grpc://{NAME}:1", {"http_proxy": bad}) == "http_proxy"
    assert flight._grpc_proxy_unusable(f"grpc://{NAME}:1", {"grpc_proxy": bad, "https_proxy": "x"}) == "grpc_proxy"


URLLIB_REFUSED = [
    "http:/alice:s3cr3t@127.0.0.1:1", "http:/proxy:3128",  # urllib cannot read either and would print it whole "http://alice:s3cr3t/kw9d%40127.0.0.1:1", "http://alice:s3cr3t%40127.0.0.1:1",
    "http://alice@kwzz:9dd9/x@127.0.0.1:1", "http://alice:s3cr3t@kw 9dd/x@127.0.0.1:1",
    "http://alice:s3cr3t%2540127.0.0.1:1", "http://alice:s3cr3t%23%40127.0.0.1:1",
]
URLLIB_TAKEN = [
    "http://127.0.0.1:3128", "http://alice:s3/cr3t@127.0.0.1:1", "http://alice:s3?cr3t@127.0.0.1:1",
    "http://alice:s3#cr3t@127.0.0.1:1", "http://alice:s3@cr3t@127.0.0.1:1", "alice:s3cr3t@127.0.0.1:1",
    "http://alice:p%40ss@proxy.corp.example:3128/", "http://proxy:3128/x",
    "http://proxy_1:3128",  # no user part: a host that is not plain is used as it always was
    "http://alice:s3cr3t@pro%78y:3128",  # urllib decodes the host it takes ("proxy:3128") before using it
]


@pytest.mark.parametrize("value", URLLIB_REFUSED)
def test_the_urllib_gate_refuses(value):
    assert flight._urllib_proxy_unusable(value) is True


@pytest.mark.parametrize("value", URLLIB_TAKEN)
def test_the_urllib_gate_takes(value):
    assert flight._urllib_proxy_unusable(value) is False


# --- Honest values still go through the proxy and store every row -------------------------------------------------


class SixToFour:
    """A listener on [::1] that passes every connection to a listener on 127.0.0.1, so the tests' proxy, which
    listens on IPv4, can be named by an IPv6 literal."""

    def __init__(self, port: int) -> None:
        self._target = port
        self._listener = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        self._listener.bind(("::1", 0))
        self._listener.listen(16)
        self._listener.settimeout(0.1)
        self.port = self._listener.getsockname()[1]
        self._stopped = threading.Event()
        self._threads = [threading.Thread(target=self._accept, daemon=True)]
        self._threads[0].start()

    def _accept(self) -> None:
        while not self._stopped.is_set():
            try:
                client, _ = self._listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            upstream = socket.create_connection(("127.0.0.1", self._target))
            for one, other in ((client, upstream), (upstream, client)):
                thread = threading.Thread(target=self._pump, args=(one, other), daemon=True)
                thread.start()
                self._threads.append(thread)

    @staticmethod
    def _pump(one: socket.socket, other: socket.socket) -> None:
        try:
            while True:
                data = one.recv(65536)
                if not data:
                    break
                other.sendall(data)
        except OSError:
            pass
        finally:
            for sock in (one, other):
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def stop(self) -> None:
        self._stopped.set()
        self._listener.close()
        for thread in self._threads:
            thread.join(5)


# Proxy URLs in real use, "{P}" the proxy's address as 127.0.0.1:port, "{L}" as localhost:port, "{V6}" as [::1]:port;
# with the user and password the proxy is expected to receive, decoded.
HONEST = [
    ("http://{P}", None), ("http://{P}/", None), ("HTTP://{P}", None), ("Http://{P}/", None), ("http://{L}", None),
    ("http://{V6}", None), ("http://{V6}/", None), ("http://user:pass@{P}", "user:pass"),
    ("http://user:pass@{L}/", "user:pass"), ("http://user:pass@{V6}", "user:pass"),
    ("http://tq-user:p%40ss%20word@{P}", "tq-user:p@ss word"), ("http://user:p%2Fss@{P}", "user:p/ss"),
    ("http://user:p%3Fss%23x@{P}", "user:p?ss#x"), ("http://user:p%3Ass@{P}", "user:p:ss"),
    ("http://user%40corp:pass@{P}", "user@corp:pass"), ("http://user@{P}", "user"), ("http://:pass@{P}", ":pass"),
    ("http://user:@{P}", "user:"), ("http://user:p!$&'()*+,;=ss@{P}", "user:p!$&'()*+,;=ss"),
    ("http://user:p-._~ss@{P}", "user:p-._~ss"), ("http://user:pass@{P}/?x=1", "user:pass"),
    ("http://user:pass@{P}/#frag", "user:pass"), ("http://user:p%25ss@{P}", "user:p%ss"),
    ("http://user:p%2540ss@{P}", "user:p%40ss"), ("HTTP://User:Pass@{P}/", "User:Pass"),
]


def test_honest_proxy_urls_go_through_the_proxy_and_store_every_row(tmp_path, server):
    from test_sender_behind_http_proxy import STEPS, run_child

    def run(case):
        number, (shape, sent) = case
        with ConnectProxy(route_to="127.0.0.1") as proxy:
            six = SixToFour(proxy.port)
            try:
                value = shape.format(P=proxy.address, L=f"localhost:{proxy.port}", V6=f"[::1]:{six.port}")
                assert flight._grpc_proxy_unusable(f"grpc://{NAME}:{server.port}", {"https_proxy": value}) is None
                folder = tmp_path / f"h{number}"
                folder.mkdir()
                found, stderr, run_id = run_child(folder, f"grpc://{NAME}:{server.port}", {"https_proxy": value})
                requests = list(proxy.requests)
            finally:
                six.stop()
        headers = [request["headers"].get("proxy-authorization") for request in requests]
        return shape, found["ok"], server.steps(run_id) == list(range(STEPS)), len(requests) >= 1, headers, sent

    for shape, ok, stored, through, headers, sent in side_by_side(run, list(enumerate(HONEST))):
        assert (ok, stored, through) == (True, True, True), shape
        wanted = None if sent is None else "Basic " + base64.b64encode(sent.encode()).decode()
        assert set(headers) == {wanted}, (shape, headers)


# --- No route changes ---------------------------------------------------------------------------------------------

USERS = ["alice", "al/ice", "al?ice", "al#ice", "al@ice", "al%40ice", "al%2540ice", "al%2Fice"]
PASSWORDS = ["s3cr3t", "s3/cr3t", "s3?cr3t", "s3#cr3t", "s3@cr3t", "s3%23%40", "s3%2563r3t", "s3%3F", "s3 cr3t",
             "s3^cr3t"]
SEPARATORS = ["@", "%40", "%2540"]


def structured() -> list[str]:
    """58 values, "{P}" the proxy's address: each user with the plain password and each password with the plain
    user, before each separator, and seven more."""
    values = [f"http://{user}:s3cr3t{sep}{{P}}" for user in USERS for sep in SEPARATORS]
    values += [f"http://alice:{word}{sep}{{P}}" for word in PASSWORDS for sep in SEPARATORS]
    values += ["http:/alice:s3cr3t@{P}", "http://alice:s3cr3t/kw9d%40{P}", "http://alice:s3cr3t@{P}/x@y",
               "http://alice:s3cr3t%23%5E%40{P}", "http://alice:s3cr3t@kw 9dd/x@{P}", "http://alice@kwzz:9dd9/x@{P}",
               "http://{P}/x@y"]
    return list(dict.fromkeys(values))


def ours(proxy: ConnectProxy) -> list[str]:
    """The requests a proxy had from this test's clients: a CONNECT to the endpoint's name, or a webhook's POST. Another
    process on the host that connects to a port it was told is free, which the proxy has since taken, is not counted
    (seen once in a run beside other test processes, Dec 5, 2026)."""
    return [line for line in proxy.lines if NAME in line or "tensorquill-hook.invalid" in line]


RAW = """
import sys, pyarrow.flight as flight
client = flight.FlightClient(sys.argv[1])
try:
    list(client.do_action(flight.Action("x", b""), flight.FlightCallOptions(timeout=1.0)))
except Exception:
    pass
client.close()
"""


def test_no_value_a_gate_refuses_reached_the_proxy_with_that_library_before(tmp_path):
    """A bare client of each library, with no option of the SDK's, given each structured value the gate refuses: none
    reached the proxy, but for the one class gRPC's gate refuses on purpose (an "@" after the proxy's address, in a
    path here, with a user part or without), which did reach it, the only route this changes."""
    pytest.importorskip("pyarrow.flight")
    values = structured()
    assert len(values) == 58

    def grpc_run(shape):
        with ConnectProxy(route_to="127.0.0.1") as proxy:
            value = shape.format(P=proxy.address)
            refused = flight._grpc_proxy_unusable(f"grpc://{NAME}:1", {"https_proxy": value}) is not None
            if refused:
                subprocess.run([sys.executable, "-c", RAW, f"grpc://{NAME}:{refused_port()}"], capture_output=True,
                               timeout=60, env=environment_without_proxies(SOURCE, https_proxy=value))
            return shape, refused, len(ours(proxy))

    def urllib_run(shape):
        with ConnectProxy(route_to="127.0.0.1") as proxy:
            value = shape.format(P=proxy.address)
            refused = flight._urllib_proxy_unusable(value)
            if refused:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": value}))
                try:
                    opener.open(f"http://tensorquill-hook.invalid:{refused_port()}/x", timeout=2)
                except Exception:  # noqa: BLE001  any failure: only whether the proxy was asked is read
                    pass
            return shape, refused, len(ours(proxy))

    grpc = side_by_side(grpc_run, values)
    reached = [shape for shape, refused, seen in grpc if refused and seen]
    assert reached == ["http://alice:s3cr3t@{P}/x@y", "http://{P}/x@y"]
    assert sum(refused for _, refused, _ in grpc) == 40
    found = [urllib_run(shape) for shape in values]
    assert [shape for shape, refused, seen in found if refused and seen] == []
    assert sum(refused for _, refused, _ in found) == 37


# --- What a refused value does ------------------------------------------------------------------------------------

PAIR = r'''
import json, sys, time
from pathlib import Path
from tensorquill.flight import FlightSender, Heartbeat

path, endpoint = Path(sys.argv[1]), sys.argv[2]
heartbeat = Heartbeat(endpoint, "run-q", 0, interval=0.2, stack_seconds=None)
heartbeat.counter = lambda: 0
sender = FlightSender(path, endpoint, "run-q", 0, backoff_cap=0.2, hold=heartbeat.first_sent)
started = time.monotonic()
ok = sender.close(5.0)
took = time.monotonic() - started
time.sleep(0.3)
heartbeat.close()
print(json.dumps({"ok": ok, "took": took, "error": f"{sender.last_error}", "type": type(sender.last_error).__name__,
                  "beat": type(heartbeat.last_error).__name__, "beats": heartbeat.sent}))
'''


def test_a_refused_value_stops_the_sender_and_the_heartbeat_and_the_send_command_sends_the_file_after(tmp_path,
                                                                                                         server):
    from test_sender_behind_http_proxy import STEPS, TOKEN

    path = tmp_path / "run-q.rank0.jsonl"
    path.write_text("".join(json.dumps({"schema_version": 1, "run_id": "run-q", "rank": 0, "step": step, "ts": 1.0,
                                        "grad_norm": 0.5}) + "\n" for step in range(STEPS)), encoding="utf-8")
    before = path.read_bytes()
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        bad = f"http://alice:s3cr3t/kw9d@{proxy.address}"
        env = environment_without_proxies(SOURCE, TENSORQUILL_TOKEN=TOKEN, https_proxy=bad)
        done = subprocess.run([sys.executable, "-c", PAIR, str(path), f"grpc://{NAME}:{server.port}"],
                              capture_output=True, text=True, timeout=60, env=env, cwd=tmp_path)
        sent = subprocess.run([sys.executable, "-m", "tensorquill", "send", str(path), "--endpoint",
                               f"grpc://{NAME}:{server.port}", "--timeout", "5"], capture_output=True, text=True,
                              timeout=60, env=env, cwd=tmp_path)
        assert proxy.lines == []
    found = json.loads(done.stdout.strip().splitlines()[-1])
    words = flight.proxy_unusable_words("https_proxy")
    assert (found["ok"], found["type"], found["beat"], found["beats"]) == (False, "ProxyUnusable", "ProxyUnusable", 0)
    assert found["error"] == words and found["took"] < 2.0
    assert done.stderr.count(words) == 1, done.stderr
    assert sent.returncode == 1 and f"not confirmed: {words}" in sent.stdout, sent.stdout
    assert sent.stdout.count(words) == 1, sent.stdout  # the reason once, not again as the bytes' reason
    for text in (done.stdout, done.stderr, sent.stdout, sent.stderr):
        assert not any(word in text for word in WORDS), text
    assert path.read_bytes() == before
    assert server.steps("run-q") == []
    # The variable set right: the send command sends the file whole.
    good = environment_without_proxies(SOURCE, TENSORQUILL_TOKEN=TOKEN)
    again = subprocess.run([sys.executable, "-m", "tensorquill", "send", str(path), "--endpoint",
                            f"grpc://{NAME}:{server.port}".replace(NAME, "127.0.0.1"), "--timeout", "10"],
                           capture_output=True, text=True, timeout=60, env=good, cwd=tmp_path)
    assert again.returncode == 0, again.stdout + again.stderr
    assert server.steps("run-q") == list(range(STEPS))


TRIGGER = r'''
import json, os, sys
from pathlib import Path
from tensorquill.evidence import watch
from tensorquill.trigger import Trigger

folder, hook = Path(sys.argv[1]), sys.argv[2]
source = folder / "run-t.rank0.jsonl"
source.write_text("".join(json.dumps({"run_id": "run-t", "rank": 0, "attempt": 1, "step": step,
                                      "grad_norm": "nan" if step == 30 else 1.0}) + chr(10) for step in range(40)),
                  encoding="utf-8")
said = []
trigger = Trigger(webhook=hook, attempts=2, retry_seconds=0.0, webhook_timeout=2.0, log=said.append,
                  state_path=folder / "state.json")
watch(source, interval=0.0, polls=4, trigger=trigger)
trigger.close(wait=2)
print(json.dumps({"said": said, "deliveries": [delivery["webhook"] for delivery in trigger.deliveries]}, default=str))
'''


def run_trigger(folder: Path, hook: str, **env: str) -> tuple[dict, str, str]:
    folder.mkdir(exist_ok=True)
    done = subprocess.run([sys.executable, "-c", TRIGGER, str(folder), hook], capture_output=True, text=True,
                          timeout=120, env=environment_without_proxies(SOURCE, **env))
    assert done.returncode == 0, done.stderr[-3000:]
    state = folder / "state.json"
    return json.loads(done.stdout.strip().splitlines()[-1]), done.stderr, state.read_text() if state.exists() else ""


@pytest.mark.parametrize("variable, scheme", [("http_proxy", "http"), ("HTTP_PROXY", "http"), ("https_proxy", "https")])
def test_a_refused_value_makes_the_trigger_post_nothing_and_keep_the_sentence_alone(tmp_path, variable, scheme):
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        found, stderr, state = run_trigger(tmp_path / "t", f"{scheme}://tensorquill-hook.invalid:9/hook",
                                           **{variable: f"http://alice:s3cr3t/kw9d%40{proxy.address}"})
        assert proxy.lines == []
    words = flight.proxy_unusable_words(variable)
    assert [delivery["status"] for delivery in found["deliveries"]] == ["gave_up"]
    assert [delivery["error"] for delivery in found["deliveries"]] == [words]
    assert [entry["webhook"]["error"] for entry in json.loads(state)["deliveries"]] == [words]
    lines = [line for line in found["said"] if words in line]
    assert len(lines) == 1 and lines[0].endswith(f"{words}; not posted. To post it, correct the variable, stop the "
                                                 f"watcher and remove this incident from {tmp_path / 't' / 'state.json'}")
    assert not any(word in json.dumps(found) + stderr + state for word in WORDS)
    # As the line says: a watcher started again on the same state file with the variable set right posts nothing.
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        again, _, _ = run_trigger(tmp_path / "t", f"{scheme}://tensorquill-hook.invalid:9/hook",
                                  **{variable: proxy.url()})
        assert proxy.lines == []
    assert [delivery["status"] for delivery in again["deliveries"]] == ["gave_up"]


@pytest.fixture
def receiver():
    """A webhook on loopback that answers 200 to every POST and keeps the paths it was posted."""
    import http.server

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

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hook)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    server.posted = posted
    yield server
    server.shutdown()
    server.server_close()
    thread.join(5)


@pytest.mark.parametrize("variable, shape, sent", [
    ("http_proxy", "http://{P}", None), ("http_proxy", "http://{P}/", None), ("HTTP_PROXY", "HTTP://{P}", None),
    ("http_proxy", "http://user:pass@{P}", "user:pass"), ("http_proxy", "http://user:p%40ss@{P}", "user:p@ss"),
    ("http_proxy", "http://user:s3/cr3t@{P}", "user:s3/cr3t"), ("http_proxy", "http://user:s3?cr3t@{P}", "user:s3?cr3t"),
    ("HTTP_PROXY", "http://user:p%2Fss@{P}/", "user:p/ss"),
])
def test_honest_proxy_urls_still_carry_the_webhook(tmp_path, receiver, variable, shape, sent):
    """urllib's gate refuses none of these: the webhook goes through the proxy and is delivered, the decoded user and
    password in its Proxy-Authorization header (urllib reads a raw "/" or "?" in a password right)."""
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        value = shape.format(P=proxy.address)
        assert flight._urllib_proxy_unusable(value) is False
        found, _, _ = run_trigger(tmp_path / "t", f"http://tensorquill-hook.invalid:{receiver.server_port}/hook",
                                  **{variable: value})
        headers = [request["headers"].get("proxy-authorization") for request in proxy.requests]
    assert [delivery["status"] for delivery in found["deliveries"]] == ["delivered"]
    assert receiver.posted == ["/hook"]
    assert headers == [None if sent is None else "Basic " + base64.b64encode(sent.encode()).decode()]


def test_with_no_proxy_the_trigger_keeps_the_libraries_words(tmp_path):
    """The proxy's answer is worded by its code only when a proxy carries the webhook: a webhook of its own that
    answers a status line http.client cannot read keeps http.client's words, which name no proxy."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(4)
    listener.settimeout(0.2)
    stopped = threading.Event()

    def answer():  # every try of the delivery
        while not stopped.is_set():
            try:
                client, _ = listener.accept()
            except OSError:
                continue
            client.recv(65536)
            client.sendall(b"not http at all\r\n\r\n")
            client.close()

    thread = threading.Thread(target=answer, daemon=True)
    thread.start()
    found, _, _ = run_trigger(tmp_path / "t", f"http://127.0.0.1:{listener.getsockname()[1]}/hook")
    stopped.set()
    thread.join(5)
    listener.close()
    error = found["deliveries"][0]["error"]
    assert "could not be reached" in error and "proxy" not in error and "not http at all" in error, error


# --- With a plain host, nothing a proxy answers carries the credentials into what is kept -----------------------


class Echo:
    """A proxy that answers every request with what it was sent, the Proxy-Authorization header decoded too, in its
    status line, a header and its body: as status, or as a status line that is not HTTP ("garbage") or of an HTTP
    version no client reads ("badversion")."""

    def __init__(self, status: object) -> None:
        self.status = status
        self.requests = 0
        self._listener = socket.socket()
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(32)
        self._listener.settimeout(0.1)
        self.address = f"127.0.0.1:{self._listener.getsockname()[1]}"
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stopped.is_set():
            try:
                client, _ = self._listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            self.requests += 1
            try:
                client.settimeout(5)
                head = b""
                while b"\r\n\r\n" not in head:
                    data = client.recv(4096)
                    if not data:
                        break
                    head += data
                text = head.decode("latin-1")
                auth = next((line.split(":", 1)[1].strip() for line in text.split("\r\n")
                             if line.lower().startswith("proxy-authorization:")), "")
                echo = f"{auth} {base64.b64decode(auth.split()[-1]).decode() if auth else ''}"
                if self.status == "garbage":
                    answer = f"{echo}\r\nX: {echo}\r\n\r\n{echo}"
                elif self.status == "badversion":
                    answer = f"HTTP/9 {echo}\r\n\r\n"
                else:
                    body = f"{text} {echo}"
                    extra = f"Location: http://{echo.split()[-1]}@x.example/\r\n" if self.status == 302 else ""
                    answer = (f"HTTP/1.1 {self.status} Echo {echo}\r\nProxy-Authenticate: Basic realm=\"{echo}\"\r\n"
                              f"X-Echo: {echo}\r\n{extra}Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
                              f"{body}")
                client.sendall(answer.encode())
            except OSError:
                pass
            finally:
                client.close()

    def stop(self) -> None:
        self._stopped.set()
        self._listener.close()
        self._thread.join(5)


SENDER = r'''
import json, sys, time
from pathlib import Path
from tensorquill.flight import FlightSender, Heartbeat

path = Path(sys.argv[1])
path.write_text(json.dumps({"schema_version": 1, "run_id": "run-e", "rank": 0, "step": 0, "ts": 1.0}) + chr(10))
heartbeat = Heartbeat("grpc://tensorquill-remote.invalid:1", "run-e", 0, interval=0.2, stack_seconds=None)
heartbeat.counter = lambda: 0
sender = FlightSender(path, "grpc://tensorquill-remote.invalid:1", "run-e", 0, backoff_cap=0.2)
time.sleep(1.5)
sender.close(0.3)
heartbeat.close()
print(json.dumps({"error": f"{sender.last_error!r}", "end": f"{sender.last_stream_end}",
                  "beat": f"{heartbeat.last_error!r}"}))
'''


@pytest.mark.parametrize("status", [407, 403, 302, 502, "garbage", "badversion"])
def test_a_proxy_that_echoes_the_credentials_puts_none_of_them_in_what_is_kept(tmp_path, status):
    pytest.importorskip("pyarrow.flight")
    echo = Echo(status)
    try:
        proxy = f"http://alice:s3cr3t@{echo.address}"
        with ThreadPoolExecutor(max_workers=3) as pool:  # the sender and the two triggers side by side
            sending = pool.submit(subprocess.run, [sys.executable, "-c", SENDER, str(tmp_path / "run-e.rank0.jsonl")],
                                  capture_output=True, text=True, timeout=60,
                                  env=environment_without_proxies(SOURCE, https_proxy=proxy))
            triggers = list(pool.map(lambda scheme: run_trigger(tmp_path / scheme,
                                                                f"{scheme}://tensorquill-hook.invalid:9/hook",
                                                                **{f"{scheme}_proxy": proxy}), ("http", "https")))
            done = sending.result()
        assert done.returncode == 0, done.stderr[-3000:]
    finally:
        echo.stop()
    assert echo.requests >= 3
    said = done.stdout + done.stderr + "".join(json.dumps(found) + stderr + state for found, stderr, state in triggers)
    assert [word for word in WORDS if word in said] == []
    assert all(found["deliveries"][0]["status"] == "gave_up" for found, _, _ in triggers)


def test_no_proxy_keeps_a_value_urllib_can_read_out_of_the_trigger_gate(monkeypatch):
    """A webhook no_proxy keeps off the proxy is posted direct, whatever the proxy's host: urllib asks proxy_bypass for
    a value it can read. A value it cannot read is refused even then, since urllib reads it first and raises with it
    whole (the review of ea3f1bf6)."""
    from tensorquill.trigger import _proxy_of

    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("http_proxy", "http://alice:s3cr3t/kw9d%40127.0.0.1:1")  # readable; its host is not plain
    monkeypatch.setenv("no_proxy", "hook.example")
    assert _proxy_of("http://hook.example:9/x", "hook.example:9") == (False, None)
    monkeypatch.delenv("no_proxy")
    assert _proxy_of("http://hook.example:9/x", "hook.example:9") == (True, flight.proxy_unusable_words("http_proxy"))
    monkeypatch.setenv("http_proxy", "http:/alice:s3cr3t@127.0.0.1:1")  # urllib cannot read it
    monkeypatch.setenv("no_proxy", "hook.example")
    assert _proxy_of("http://hook.example:9/x", "hook.example:9") == (True, flight.proxy_unusable_words("http_proxy"))


def test_the_trigger_keeps_a_proxys_answer_as_its_code_and_standard_phrase():
    from http.client import BadStatusLine, InvalidURL

    from tensorquill.trigger import _proxy_answer_words

    assert _proxy_answer_words(OSError("Tunnel connection failed: 407 Basic YWxp alice:s3cr3t")) == \
        "the proxy answered the tunnel with HTTP 407 Proxy Authentication Required"
    assert _proxy_answer_words(OSError("Tunnel connection failed: 599 alice")) == \
        "the proxy answered the tunnel with HTTP 599"
    assert _proxy_answer_words(BadStatusLine("alice:s3cr3t")) == "the proxy's answer could not be read (BadStatusLine)"
    assert _proxy_answer_words(InvalidURL("nonnumeric port: 's3cr3t'")) == \
        "the proxy's address cannot be used (InvalidURL)"
    assert _proxy_answer_words(ConnectionRefusedError(61, "Connection refused")) is None


# --- Warnings under -W error, and nothing for threading.excepthook -----------------------------------------------

HOOKED = r'''
import json, sys, threading, time
from pathlib import Path
from tensorquill.flight import FlightSender, Heartbeat

caught = []
threading.excepthook = lambda args: caught.append(f"{args.exc_type.__name__}")
path = Path(sys.argv[1])
path.write_text(json.dumps({"schema_version": 1, "run_id": "run-h", "rank": 0, "step": 0, "ts": 1.0}) + chr(10))
heartbeat = Heartbeat("grpc://tensorquill-remote.invalid:1", "run-h", 0, interval=0.2, stack_seconds=None)
heartbeat.counter = lambda: 0
sender = FlightSender(path, "grpc://tensorquill-remote.invalid:1", "run-h", 0, backoff_cap=0.2)
time.sleep(1.0)
sender.close(0.3)
heartbeat.close()
print(json.dumps({"caught": caught}))
'''


@pytest.mark.parametrize("value", ["http://alice:s3cr3t/kw9d@127.0.0.1:{port}", "http://alice:s3cr3t@127.0.0.1:{port}"],
                         ids=["refused", "taken"])
def test_under_w_error_with_grpc_trace_nothing_raises_and_no_thread_dies(tmp_path, value):
    """python -W error makes the trace warning an error: it is logged instead (manifest._say), and the sender's and
    the heartbeat's threads end no failure in threading.excepthook."""
    pytest.importorskip("pyarrow.flight")
    # Without NumPy, importing PyTorch itself warns ("Failed to initialize NumPy"), which -W error would turn into an
    # error before any line of the SDK runs (CI's server shards install no NumPy).
    done = subprocess.run([sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy", "-c", HOOKED,
                           str(tmp_path / "run-h.rank0.jsonl")],
                          capture_output=True, text=True, timeout=60,
                          env=environment_without_proxies(SOURCE, GRPC_TRACE="all",
                                                          https_proxy=value.format(port=refused_port())))
    assert done.returncode == 0, done.stderr[-3000:]
    assert json.loads(done.stdout.strip().splitlines()[-1]) == {"caught": []}
    traced = done.stderr.count("GRPC_TRACE is set")
    assert traced == (0 if "kw9d" in value else 1)
