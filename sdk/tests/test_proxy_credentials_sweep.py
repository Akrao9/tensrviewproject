"""A sweep of proxy values with dummy credentials through every client of the SDK that reads one (lane X2 of the first
release's fixes, Dec 5, 2026, its round 2's gate): the sender and the heartbeat (pyarrow's Flight client, gRPC's C
core), the send command (the sender again, one per file) and the trigger's webhook (urllib). No piece of the
credentials may reach standard error, a kept error or kept text of the sender or the heartbeat, the offset file, the
send command's lines, or the trigger's lines, kept delivery error and the files it writes. A value a library's gate
refuses (flight._grpc_proxy_unusable, flight._urllib_proxy_unusable) makes no request of the proxy, the sender's and
the heartbeat's error is ProxyUnusable and its sentence is said, and the trigger keeps that sentence alone; every
other error's type is the one the same client meets with no proxy variable set (the baseline) or with the same proxy
named without credentials (the reference case of each condition), since nothing the SDK keeps is rewritten.

The shapes are the structured ones below, the shapes of the review of e03990f7 (a "%25"-encoded character, "%23",
"%3F" or "%2540" before the address, a raw "/" with "%40"), and 24 drawn by a seeded generator that puts "/", "?",
"#", "@", ":", " ", "%" and "^" in the user and password, each raw, percent-encoded once or twice, before a raw,
encoded or doubly encoded "@". Six proxy conditions: down, 407, 403, 502, reset, a host that does not resolve; and a
run through a proxy to a real server whose offset files are read. Each condition runs in two child processes, the
refused cases first against a proxy that must see none of them; a child sets the variables case by case (gRPC and
urllib read them at each connection). A piece is a run of three or more letters and digits of the user or the
password, as written and percent-decoded once and twice; the baseline child holds that the words appear in nothing
said without them. Every shape runs with https_proxy for gRPC and http_proxy for the trigger, and five of them
(OTHER_SHAPES) with each other variable. Measured with pyarrow 26.0.1 (gRPC 1.81.1) and Python 3.12 on an Apple M1
Pro, Dec 5, 2026."""

from __future__ import annotations

import json
import random
import re
import socket
import struct
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote

import pytest

import tensorquill
from connect_proxy import ConnectProxy, environment_without_proxies, refused_port
from tensorquill import flight

SOURCE = str(Path(tensorquill.__file__).resolve().parents[1])
NAME = "tensorquill-remote.invalid"  # resolves nowhere: reached only through a proxy
TOKEN = "tq-sweep-token-5c1e"

# The proxy URLs, "{P}" standing for the proxy's address. Words: user "alice", "zqvx"; password "s3cr3t", "kw9d".
SHAPES = {
    "plain": "http://alice:s3cr3t@{P}",
    "pw-slash": "http://alice:s3cr3t/kw9d@{P}",
    "pw-query": "http://alice:s3cr3t?kw9d@{P}",
    "pw-hash": "http://alice:s3cr3t#kw9d@{P}",
    "pw-at": "http://alice:s3cr3t@kw9d@{P}",
    "pw-colon": "http://alice:s3cr3t:kw9d@{P}",
    "pw-percent": "http://alice:s3cr3t%kw9d@{P}",
    "pw-encoded": "http://alice:s3cr3t%2Fkw9d@{P}",
    "pw-encoded-letter": "http://alice:s%33cr3t@{P}",
    "pw-encoded-at": "http://alice:s3cr3t%40{P}",  # gRPC's host is all of it, decoded: "alice:s3cr3t@127.0.0.1:..."
    "user-slash": "http://alice/zqvx:s3cr3t@{P}",
    "user-query": "http://alice?zqvx:s3cr3t@{P}",
    "user-hash": "http://alice#zqvx:s3cr3t@{P}",
    "user-at": "http://alice@zqvx:s3cr3t@{P}",
    "user-encoded": "http://alice%40zqvx:s3cr3t@{P}",
    "user-encoded-letter": "http://al%69ce:s3cr3t@{P}",
    "both-slash": "http://alice/zqvx:s3cr3t/kw9d@{P}",
    "host-from-user-port": "http://alice@kwzz:9dd9/x@{P}",  # urllib's host "kwzz:9dd9": "nonnumeric port: '9dd9'"
    "host-from-pw-blank": "http://alice:s3cr3t@kw 9dd/x@{P}",  # "URL can't contain control characters. 'kw 9dd'"
    "empty-user": "http://:s3cr3t@{P}",
    "user-only": "http://alice@{P}",
    "ipv6-host": "http://alice:s3cr3t@[::1]:{port}",
    "upper-scheme": "HTTP://alice:s3cr3t@{P}",
    "refused-blank": "http://alice:s3cr3t?kw 9d@{P}",
    "refused-hash": "http://alice:s3cr3t#kw#9d@{P}",
    "refused-scheme": "alice_x:s3cr3t@{P}",
    "no-scheme": "alice:s3cr3t@{P}",
    "one-slash": "http:/alice:s3cr3t@{P}",
    # The review of e03990f7: gRPC decodes the host it takes twice, and ends it at a decoded "#" or "?".
    "pw-encoded-twice": "http://alice:s3%2563r3t/kw9d@{P}",
    "at-encoded-twice": "http://alice:s3cr3t%2540{P}",
    "hash-at-encoded": "http://alice:s3cr3t%23%40{P}",
    "query-at-encoded": "http://alice:s3cr3t%3F%40{P}",
    "hash-caret-at-encoded": "http://alice:s3cr3t%23%5E%40{P}",
    "slash-then-at-encoded": "http://alice:s3cr3t/kw9d%40{P}",
}


def drawn(count: int = 24, seed: int = 20261205) -> dict[str, str]:
    """Proxy URLs drawn by a seeded generator: the user and password words joined by "/", "?", "#", "@", ":", " ",
    "%" and "^", each raw, percent-encoded or encoded twice, before a raw, encoded or doubly encoded "@"."""
    rng = random.Random(seed)

    def char(ch: str) -> str:
        roll = rng.random()
        return ch if roll < 0.4 else f"%{ord(ch):02X}" if roll < 0.75 else f"%25{ord(ch):02X}"

    def part(words: tuple[str, ...]) -> str:
        text = rng.choice(words)
        for _ in range(rng.randint(0, 2)):
            text += char(rng.choice("/?#@: %^")) + rng.choice(words)
        return text

    return {f"drawn-{n}": f"http://{part(('alice', 'zqvx'))}:{part(('s3cr3t', 'kw9d'))}"
                          f"{rng.choice(['@', '@', '%40', '%2540'])}{{P}}" for n in range(count)}


SHAPES.update(drawn())
# The variables each client is run with: every shape in the first, the shapes in OTHER_SHAPES in the rest.
GRPC_VARIABLES = ("https_proxy", "grpc_proxy", "http_proxy")
TRIGGER_VARIABLES = ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "ALL_PROXY")
OTHER_SHAPES = ("plain", "pw-slash", "user-at", "refused-blank", "one-slash")


def pieces(url: str) -> set[str]:
    """The runs of three or more letters and digits of what stands before the URL's last '@', in the URL as written
    and percent-decoded, its scheme left out."""
    words = set()
    for text in (url, unquote(url), unquote(unquote(url))):
        before = re.sub(r"^[A-Za-z][A-Za-z0-9+.-]*:/{0,2}(?=[^@]*@)", "", text).rpartition("@")[0]
        words.update(re.findall(r"[A-Za-z0-9]{3,}", before))
    return words - {"http"}


ALL_PIECES = set().union(*(pieces(url) for url in SHAPES.values()))


def cases(variables: tuple[str, ...]) -> list[tuple[str, str, str]]:
    return ([(f"{variables[0]}:{name}", variables[0], url) for name, url in SHAPES.items()]
            + [(f"{variable}:{name}", variable, SHAPES[name]) for variable in variables[1:] for name in OTHER_SHAPES])


class Resetter:
    """A listener that answers every connection with a TCP reset (SO_LINGER 0), as a proxy that drops its clients."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(64)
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
            client.settimeout(0.5)
            try:  # the request's first line, read before the reset, so a test counts only its own clients
                self.lines.append(client.recv(4096).decode("latin-1").split("\r\n", 1)[0])
            except OSError:
                pass
            client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            client.close()

    def __enter__(self) -> "Resetter":
        return self

    def __exit__(self, *exc: object) -> None:
        self._stopped.set()
        self._thread.join(5)
        self._listener.close()


CONDITIONS = ("down", "407", "403", "502", "reset", "unresolvable")


def proxy_for(condition: str, stack):
    """The proxy's address for a condition, its listener entered into stack, and a function that counts the
    connections or requests it has had (None for a proxy that does not listen)."""
    if condition == "down":
        return f"127.0.0.1:{refused_port()}", None
    if condition == "unresolvable":
        return "proxy-gone.invalid:3128", None
    if condition == "reset":
        resetter = stack.enter_context(Resetter())
        return resetter.address, lambda: len(ours(resetter.lines))
    if condition in ("502", "through"):  # the tunnel taken; behind it nothing listens (502), or the server
        proxy = stack.enter_context(ConnectProxy(route_to="127.0.0.1"))
    else:
        proxy = stack.enter_context(ConnectProxy(refuse=403) if condition == "403"
                                    else ConnectProxy(credentials="other-user:other-pass"))
    return proxy.address, lambda: len(ours(proxy.lines))


def ours(lines: list[str]) -> list[str]:
    """The requests from this test's clients (a CONNECT to the endpoint's name, a webhook's POST): another process on
    the host may connect to a port it was told is free, which a proxy here has since taken."""
    return [line for line in lines if NAME in line or "tensorquill-hook.invalid" in line]


# What a child keeps that is text, walked: strings, bytes, containers, and an error's str, repr, args and attributes.
WALK = r'''
def texts(value, seen=None, depth=0):
    seen = set() if seen is None else seen
    if id(value) in seen or depth > 6:
        return
    seen.add(id(value))
    if isinstance(value, str):
        yield value
    elif isinstance(value, bytes):
        yield value.decode("utf-8", "replace")
    elif isinstance(value, dict):
        for key, item in list(value.items()):
            yield from texts(key, seen, depth + 1)
            yield from texts(item, seen, depth + 1)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in list(value):
            yield from texts(item, seen, depth + 1)
    elif isinstance(value, BaseException):
        yield str(value)
        yield repr(value)
        yield from texts(value.args, seen, depth + 1)
        yield from texts(dict(getattr(value, "__dict__", {})), seen, depth + 1)
        for linked in (value.__cause__, value.__context__):
            if linked is not None:
                yield from texts(linked, seen, depth + 1)


def hits(where, value, words, found):
    for text in texts(value):
        for word in words:
            if word in text:
                found.append(f"{where}: {word}")


def files_hits(folder, skip, words, found):
    read = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path not in skip:
            hits(path.name, path.read_bytes(), words, found)
            read.append(path.name)
    return read
'''

GRPC_CHILD = WALK + r'''
import json, os, sys, time
from pathlib import Path
from tensorquill import flight, send
from tensorquill.flight import FlightSender, Heartbeat

folder, endpoint, plan = Path(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])
for number, (case, variable, value, words) in enumerate(plan):
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            del os.environ[name]
    if variable:
        os.environ[variable] = value
    where = folder / f"c{number}"
    where.mkdir()
    path = where / f"run-s{number}.rank0.jsonl"
    with open(path, "w", encoding="utf-8") as file:
        for step in range(5):
            file.write(json.dumps({"schema_version": 1, "run_id": f"run-s{number}", "rank": 0, "step": step,
                                   "ts": 1.0}) + chr(10))
    print(f"=== {case}", file=sys.stderr, flush=True)
    heartbeat = Heartbeat(endpoint, f"run-s{number}", 0, interval=0.2, stack_seconds=None)
    heartbeat.counter = lambda: 0
    sender = FlightSender(path, endpoint, f"run-s{number}", 0, backoff_cap=0.2)
    deadline, size = time.monotonic() + 3.0, path.stat().st_size
    while time.monotonic() < deadline and not (
            (sender.last_error is not None or sender.acked_offset >= size)
            and (heartbeat.last_error is not None or heartbeat.sent > 0)):
        time.sleep(0.02)
    ok = sender.close(0.3)
    heartbeat.close()
    found = []
    hits("sender", vars(sender), words, found)
    hits("heartbeat", vars(heartbeat), words, found)
    other = where / "send"
    other.mkdir()
    sent = other / f"run-c{number}.rank0.jsonl"
    sent.write_bytes(path.read_bytes())
    lines = []
    send.main([str(sent), "--endpoint", endpoint, "--timeout", "0.5"], out=lines.append)
    print(chr(10).join(lines), file=sys.stderr, flush=True)
    hits("send lines", lines, words, found)
    read = files_hits(where, {path, sent}, words, found)
    print(json.dumps({"case": case, "found": found, "files": read, "ok": ok,
                      "types": [type(sender.last_error).__name__, type(heartbeat.last_error).__name__]}), flush=True)
'''

TRIGGER_CHILD = WALK + r'''
import json, os, sys
from pathlib import Path
from tensorquill.evidence import watch
from tensorquill.trigger import Trigger

folder, plan = Path(sys.argv[1]), json.loads(sys.argv[2])
for number, (case, variable, value, words) in enumerate(plan):
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            del os.environ[name]
    if variable:
        os.environ[variable] = value
    where = folder / f"t{number}"
    where.mkdir()
    source = where / "run-t.rank0.jsonl"
    with open(source, "w", encoding="utf-8") as file:
        for step in range(40):
            file.write(json.dumps({"run_id": "run-t", "rank": 0, "attempt": 1, "step": step,
                                   "grad_norm": "nan" if step == 30 else 1.0}) + chr(10))
    print(f"=== {case}", file=sys.stderr, flush=True)
    scheme = "https" if variable.lower() == "https_proxy" else "http"
    said = []
    trigger = Trigger(webhook=f"{scheme}://tensorquill-hook.invalid:9/hook", attempts=1, webhook_timeout=2.0,
                      log=said.append)
    watch(source, interval=0.0, polls=3, trigger=trigger)
    trigger.close(wait=2)
    print(chr(10).join(said), file=sys.stderr, flush=True)
    found = []
    hits("trigger lines", said, words, found)
    hits("deliveries", trigger.deliveries, words, found)
    files_hits(where, {source}, words, found)
    errors = [delivery["webhook"].get("error") for delivery in trigger.deliveries]
    print(json.dumps({"case": case, "found": found, "tried": len(errors), "errors": errors}), flush=True)
'''


def run(script: str, *args: str, token: str = TOKEN) -> tuple[list[dict], str]:
    done = subprocess.run([sys.executable, "-c", script, *args], capture_output=True, text=True, timeout=300,
                          env=environment_without_proxies(SOURCE, TENSORQUILL_TOKEN=token))
    assert done.returncode == 0, done.stderr[-4000:]
    return [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")], done.stderr


def plan_of(variables, proxy: str) -> list:
    port = proxy.rpartition(":")[2] if proxy[0].isdigit() else str(refused_port())
    return [[case, variable, url.format(P=proxy, port=port), sorted(pieces(url))]
            for case, variable, url in cases(variables)]


def no_piece_anywhere(results: list[dict], stderr: str) -> None:
    kept = [f"{result['case']}: {hit}" for result in results if "case" in result for hit in result["found"]]
    assert kept == []
    said = sorted({word for word in ALL_PIECES if word in stderr})
    assert said == [], [line for line in stderr.splitlines() if any(word in line for word in said)][:10]


def grpc_refuses(endpoint: str, variable: str, value: str) -> bool:
    return flight._grpc_proxy_unusable(endpoint, {variable: value}) is not None


def trigger_refuses(variable: str, value: str) -> bool:
    return variable.lower() in ("http_proxy", "https_proxy") and flight._urllib_proxy_unusable(value)


def two_children(script, folder, plan, refuses, asked, *args, token=TOKEN):
    """The refused cases in one child, against a proxy that must be asked nothing by them, then the others."""
    refused = [case for case in plan if refuses(case)]
    taken = [case for case in plan if not refuses(case)]
    for name in ("refused", "taken0", "taken1"):
        (folder / name).mkdir(parents=True)
    before = asked() if asked else 0
    first = run(script, str(folder / "refused"), *args, json.dumps(refused), token=token) if refused else ([], "")
    requests = (asked() if asked else 0) - before

    def half(part):  # the others in two children side by side
        return run(script, str(folder / f"taken{part}"), *args, json.dumps(taken[part::2]), token=token)

    with ThreadPoolExecutor(max_workers=2) as pool:
        halves = list(pool.map(half, range(2)))
    second = ([result for results, _ in halves for result in results], "".join(stderr for _, stderr in halves))
    return refused, first, requests, second


def check_grpc(refused, first, requests, second, allowed=None):
    for results, stderr in (first, second):
        no_piece_anywhere(results, stderr)
    assert requests == 0
    by_case = {result["case"]: result for result in first[0] if "case" in result}
    assert sorted(by_case) == sorted(case for case, *_ in refused)
    assert all(result["types"] == ["ProxyUnusable", "ProxyUnusable"] for result in by_case.values()), by_case
    for variable in {case[1] for case in refused}:
        assert flight.proxy_unusable_words(variable) in first[1]
    if allowed is not None:
        wrong = {result["case"]: result["types"] for result in second[0]
                 if "case" in result and not set(result["types"]) <= allowed}
        assert wrong == {}, allowed


def test_no_piece_of_the_credentials_reaches_what_the_sender_heartbeat_and_send_command_keep_or_say(tmp_path):
    pytest.importorskip("pyarrow.flight")
    from contextlib import ExitStack

    endpoint = f"grpc://{NAME}:{refused_port()}"

    def one(condition):
        with ExitStack() as stack:
            proxy, asked = proxy_for(condition, stack)
            plan = [["reference", "https_proxy", f"http://{proxy}", []]] + plan_of(GRPC_VARIABLES, proxy)
            return condition, *two_children(GRPC_CHILD, tmp_path / condition, plan,
                                            lambda case: grpc_refuses(endpoint, case[1], case[2]), asked, endpoint)

    def baseline():
        folder = tmp_path / "baseline"
        folder.mkdir()
        return run(GRPC_CHILD, str(folder), endpoint, json.dumps([["none", "", "", sorted(ALL_PIECES)]]))

    with ThreadPoolExecutor(max_workers=len(CONDITIONS) + 1) as pool:
        unset = pool.submit(baseline)
        found = list(pool.map(one, CONDITIONS))
        unset_results, unset_stderr = unset.result()
    assert not any(word in unset_stderr for word in ALL_PIECES)  # the words are in nothing said without them
    direct = set(unset_results[0]["types"])
    for condition, refused, first, requests, second in found:
        reference = next(result for result in second[0] if result.get("case") == "reference")
        check_grpc(refused, first, requests, second, direct | set(reference["types"]))
        assert len(first[0]) + len(second[0]) == len(cases(GRPC_VARIABLES)) + 1, condition
        assert len(refused) >= 25, condition


def test_through_a_proxy_to_the_server_the_offset_files_hold_no_piece(tmp_path):
    """The shapes whose proxy gRPC reaches go through it to a real server here, so their offset files are written (the
    sender's beside its file, the send command's beside its copy) and read for pieces with everything else kept."""
    pytest.importorskip("pyarrow.flight")
    from contextlib import ExitStack

    from test_sender_behind_http_proxy import BINARY, TOKEN as SERVER_TOKEN, Server

    if BINARY is None:
        pytest.skip("tensorquill-server is not built")
    server = Server(tmp_path / "store")
    endpoint = f"grpc://{NAME}:{server.port}"
    try:
        with ExitStack() as stack:
            proxy, asked = proxy_for("through", stack)
            plan = [["reference", "https_proxy", f"http://{proxy}", []]] + plan_of(("https_proxy",), proxy)
            refused = [case for case in plan if grpc_refuses(endpoint, case[1], case[2])]
            taken = [case for case in plan if case not in refused]
            for name in ("refused", "taken0", "taken1", "taken2", "taken3"):
                (tmp_path / "through" / name).mkdir(parents=True)
            before = asked()
            first = run(GRPC_CHILD, str(tmp_path / "through" / "refused"), endpoint, json.dumps(refused),
                        token=SERVER_TOKEN)
            requests = asked() - before

            def one(part):  # four children side by side, each with a quarter of the cases
                return run(GRPC_CHILD, str(tmp_path / "through" / f"taken{part}"), endpoint,
                           json.dumps(taken[part::4]), token=SERVER_TOKEN)

            with ThreadPoolExecutor(max_workers=4) as pool:
                parts = list(pool.map(one, range(4)))
    finally:
        server.stop()
    results = [result for part, _ in parts for result in part]
    check_grpc(refused, first, requests, (results, "".join(stderr for _, stderr in parts)))
    by_case = {result["case"]: result for result in results if "case" in result}
    stored = [case for case, result in by_case.items() if result["ok"]]
    assert "reference" in stored and "https_proxy:plain" in stored and "https_proxy:user-only" in stored, stored
    assert all(any(name.endswith(".offset") for name in by_case[case]["files"]) for case in stored), by_case


def test_no_piece_of_the_credentials_reaches_what_the_trigger_keeps_or_says(tmp_path):
    from contextlib import ExitStack

    def one(condition):
        with ExitStack() as stack:
            proxy, asked = proxy_for(condition, stack)
            plan = plan_of(TRIGGER_VARIABLES, proxy)
            return condition, *two_children(TRIGGER_CHILD, tmp_path / condition, plan,
                                            lambda case: trigger_refuses(case[1], case[2]), asked)

    with ThreadPoolExecutor(max_workers=len(CONDITIONS)) as pool:
        found = list(pool.map(one, CONDITIONS))
    for condition, refused, first, requests, second in found:
        for results, stderr in (first, second):
            no_piece_anywhere(results, stderr)
        assert requests == 0, condition
        variables = {case[0]: case[1] for case in refused}
        for result in first[0]:
            assert result["errors"] == [flight.proxy_unusable_words(variables[result["case"]])], result
        tried = [result for result in first[0] + second[0] if "case" in result]
        assert len(tried) == len(cases(TRIGGER_VARIABLES)) and all(result["tried"] == 1 for result in tried), condition
        assert len(refused) >= 10, condition


def test_the_pieces_are_what_the_sweep_says():
    assert pieces("http://alice:s%33cr3t@p:1") == {"alice", "33cr3t", "s3cr3t"}
    assert pieces("http://alice@zqvx:s3cr3t@p:1") == {"alice", "zqvx", "s3cr3t"}
    assert pieces("alice_x:s3cr3t@p:1") == {"alice", "s3cr3t"}
    assert pieces("http:/alice:s3cr3t@p:1") == {"alice", "s3cr3t"}
