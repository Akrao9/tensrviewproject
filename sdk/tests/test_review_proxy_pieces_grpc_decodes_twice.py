"""Cases from an independent review of e03990f7 (the proxy cut's round, Dec 5, 2026) where a piece of a proxy
variable's user or password still reaches standard error, a kept error or a line of the trigger, or close() is held
past its timeout, each with dummy credentials and each failing at that tip (pyarrow 26.0.1, which carries gRPC 1.81.1;
Python 3.12; an Apple M1 Pro).

What they hold, read from gRPC 1.81.1's source (src/core/util/uri.cc, src/core/resolver/resolver_registry.cc,
src/core/handshaker/http_connect/http_proxy_mapper.cc) and measured:

- gRPC percent-decodes the proxy's host twice: once when it parses the proxy variable (URI::Parse), and again when
  the host it took is parsed as the channel's target ("dns:///" and the host, ResolverRegistry::FindResolverFactory).
  So "%2563" in a password gRPC takes for a host reaches its text as "c", and "%2540" before the proxy's address as
  "@": the cut holds the host as written and decoded once only.
- The second parse also ends the host at a "?" or "#" it decoded, so with "%23%40" or "%3F%40" before the proxy's
  address gRPC says "errors resolving alice:s3cr3t", a piece the cut does not hold.
- When that second parse fails too (a decoded "#" or "?" followed by a character a fragment or query may not hold),
  gRPC writes "Error parsing URI(s). 'alice:s3cr3t#^@127.0.0.1:<port>'" to standard error for each connection, which
  no cut of the SDK reaches and no channel option of the sender's turns off.
- A raw "/" in the password with "%40" before the address: gRPC and urllib both take "alice:s3cr3t" for the proxy's
  address (http.client says "nonnumeric port: 's3cr3t'"); no "@" is in the value as written, so the cut holds nothing.
- With GRPC_TRACE set, gRPC's trace prints the host it took ("starting name resolution for alice:s3cr3t"), and the
  SDK says its GRPC_TRACE line only for a URL with a user before an "@" in its authority.
- close() asks the resolver for the endpoint's addresses (proxy_named) on the caller's thread, after its timeout.
Tests only.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import tensorquill
from connect_proxy import environment_without_proxies, refused_port

SOURCE = str(Path(tensorquill.__file__).resolve().parents[1])
NAME = "tensorquill-remote.invalid"
WORDS = ("alice", "s3cr3t", "kw9d")  # dummy credentials; none appears in anything said without them

CHILD = r'''
import json, os, sys, time
from pathlib import Path
from tensorquill.flight import FlightSender

folder, endpoint, variable, value = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
os.environ[variable] = value
path = folder / "run-r.rank0.jsonl"
path.write_text("".join(json.dumps({"schema_version": 1, "run_id": "run-r", "rank": 0, "step": step, "ts": 1.0})
                        + chr(10) for step in range(3)), encoding="utf-8")
sender = FlightSender(path, endpoint, "run-r", 0, backoff_cap=0.2)
deadline = time.monotonic() + 3.0
while time.monotonic() < deadline and sender.last_error is None:
    time.sleep(0.02)
time.sleep(0.5)
sender.close(0.3)
print(json.dumps({"last_error": f"{sender.last_error}", "last_stream_end": f"{sender.last_stream_end}"}))
'''


def sender_says(tmp_path: Path, variable: str, value: str, **extra: str) -> str:
    """Everything a sender behind the proxy URL value keeps or writes to stderr, for a proxy that is down."""
    done = subprocess.run([sys.executable, "-c", CHILD, str(tmp_path), f"grpc://{NAME}:{refused_port()}", variable,
                           value], capture_output=True, text=True, timeout=120,
                          env=environment_without_proxies(SOURCE, **extra))
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout + done.stderr


def pieces_in(text: str) -> list[str]:
    return [word for word in WORDS if word in text]


@pytest.mark.parametrize("shape", [
    "http://alice:s3%2563r3t/kw9d@127.0.0.1:{port}",  # decoded twice: "errors resolving alice:s3cr3t"
    "http://alice:s3cr3t%2540127.0.0.1:{port}",  # "%2540" decoded twice is the "@"
    "http://alice:s3cr3t%23%40127.0.0.1:{port}",  # the second parse ends the host at the decoded "#"
    "http://alice:s3cr3t%3F%40127.0.0.1:{port}",  # ... or at the decoded "?"
    "http://alice:s3cr3t/kw9d%40127.0.0.1:{port}",  # a raw "/" and "%40": no "@" as written
])
def test_no_piece_of_the_password_reaches_what_the_sender_keeps_or_says(tmp_path, shape):
    pytest.importorskip("pyarrow.flight")
    said = sender_says(tmp_path, "https_proxy", shape.format(port=refused_port()))
    assert pieces_in(said) == []


def test_grpc_does_not_write_the_host_it_cannot_parse_with_the_password_to_stderr(tmp_path):
    """gRPC's own line: "Error parsing URI(s). 'alice:s3cr3t#^@127.0.0.1:<port>'", once for each connection."""
    pytest.importorskip("pyarrow.flight")
    said = sender_says(tmp_path, "https_proxy", f"http://alice:s3cr3t%23%5E%40127.0.0.1:{refused_port()}")
    assert pieces_in(said) == []


def test_the_grpc_trace_line_is_said_whenever_the_trace_prints_a_piece(tmp_path):
    pytest.importorskip("pyarrow.flight")
    said = sender_says(tmp_path, "https_proxy", f"http://alice:s3cr3t/kw9d@127.0.0.1:{refused_port()}",
                       GRPC_TRACE="all")
    assert not pieces_in(said) or "GRPC_TRACE is set" in said


TRIGGER_CHILD = r'''
import json, os, sys
from pathlib import Path
from tensorquill.evidence import watch
from tensorquill.trigger import Trigger

folder, value = Path(sys.argv[1]), sys.argv[2]
os.environ["http_proxy"] = value
source = folder / "run-t.rank0.jsonl"
source.write_text("".join(json.dumps({"run_id": "run-t", "rank": 0, "attempt": 1, "step": step,
                                      "grad_norm": "nan" if step == 30 else 1.0}) + chr(10) for step in range(40)),
                  encoding="utf-8")
said = []
trigger = Trigger(webhook="http://tensorquill-hook.invalid:9/hook", attempts=1, webhook_timeout=2.0, log=said.append,
                  state_path=folder / "state.json")
watch(source, interval=0.0, polls=3, trigger=trigger)
trigger.close(wait=2)
print(json.dumps({"said": said, "deliveries": trigger.deliveries}, default=str))
'''


def test_no_piece_of_the_password_reaches_the_trigger_for_a_raw_slash_and_an_encoded_at(tmp_path):
    done = subprocess.run([sys.executable, "-c", TRIGGER_CHILD, str(tmp_path),
                           f"http://alice:s3cr3t/kw9d%40127.0.0.1:{refused_port()}"], capture_output=True, text=True,
                          timeout=120, env=environment_without_proxies(SOURCE))
    assert done.returncode == 0, done.stderr[-3000:]
    state = tmp_path / "state.json"
    kept = state.read_text(encoding="utf-8") if state.exists() else ""
    assert pieces_in(done.stdout + done.stderr + kept) == []  # http.client: "nonnumeric port: 's3cr3t'"


def test_close_is_not_held_past_its_timeout_by_a_lookup_for_the_proxy_line(tmp_path, monkeypatch):
    """With both GRPC_ADDRESS_HTTP_PROXY variables set and an endpoint named by a host name, close() calls
    proxy_named, which calls socket.getaddrinfo on the caller's thread: a resolver that answers in 3 s holds close(0.3)
    for 3 s (5.35 s for a 5 s resolver, measured)."""
    pytest.importorskip("pyarrow.flight")
    import socket
    import time

    from tensorquill.flight import FlightSender

    for name in ("https_proxy", "http_proxy", "grpc_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GRPC_ADDRESS_HTTP_PROXY", "127.0.0.1:1")
    monkeypatch.setenv("GRPC_ADDRESS_HTTP_PROXY_ENABLED_ADDRESSES", "10.0.0.0/8")
    real = socket.getaddrinfo

    def slow(*args, **kwargs):
        time.sleep(3)
        return real(*args, **kwargs)

    path = tmp_path / "run-g.rank0.jsonl"
    path.write_text(json.dumps({"schema_version": 1, "run_id": "run-g", "rank": 0, "step": 0, "ts": 1.0}) + "\n",
                    encoding="utf-8")
    sender = FlightSender(path, f"grpc://{NAME}:{refused_port()}", "run-g", 0, backoff_cap=0.2)
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and sender.last_error is None:
        time.sleep(0.02)
    monkeypatch.setattr(socket, "getaddrinfo", slow)
    started = time.monotonic()
    sender.close(0.3)
    assert time.monotonic() - started < 2.0
