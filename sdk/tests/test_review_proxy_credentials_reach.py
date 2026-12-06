"""Independent review of 3797aa9d (Dec 5, 2026), the commits that make the sender's lines name only the proxy variable
and cut a proxy variable's user and password out of the kept error (flight._without_proxy_credentials, which round 2
of lane X2 removed with the cut, Dec 5, 2026, for a gate; its one direct case went with it). Each test
here shows a fault found at that tip, with dummy credentials only, and fails there. Run on an Apple M1 Pro with
pyarrow 26.0.1 (gRPC 1.81.1) against the debug server binary, as test_sender_behind_http_proxy.py runs its cases."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from connect_proxy import ConnectProxy, environment_without_proxies, refused_port
from test_sender_behind_http_proxy import BINARY, NAME, SOURCE, STEPS, TOKEN, run_child, server  # noqa: F401

needs_server = pytest.mark.skipif(BINARY is None, reason="tensorquill-server is not built")


@needs_server
def test_the_kept_stream_end_holds_no_part_of_the_proxy_password(tmp_path, server):  # noqa: F811
    """sender.last_stream_end["details"] is the error's text with the token cut out and nothing else
    (FlightSender._note_stream_end): with a "/" in the password gRPC's "errors resolving alice:s3" stays in it whole,
    while last_error has it cut."""
    found, _, _ = run_child(tmp_path, f"grpc://{NAME}:{server.port}",
                            {"https_proxy": f"http://alice:s3/cr3t@127.0.0.1:{refused_port()}"}, timeout=2.0)
    # Since round 2 of lane X2 (Dec 5, 2026) nothing is cut: the sender refuses such a value before any connection
    # and its error is its own sentence, which names the variable only.
    assert "https_proxy does not name a proxy as host:port" in found["error"]
    kept = json.dumps(found["stream_end"])
    assert "alice" not in kept and "s3" not in kept, kept


@needs_server
@pytest.mark.parametrize("url", ["http://alice:s3?cr 3t@127.0.0.1:{port}", "http://alice:s3?#cr3t@127.0.0.1:{port}",
                                 "http://alice:s3#cr#3t@127.0.0.1:{port}", "http://alice:s3?cr^3t@127.0.0.1:{port}",
                                 "al_ice:s3cr3t@127.0.0.1:{port}"],
                         ids=["space-in-query", "empty-query", "second-hash", "caret-in-query", "bad-scheme"])
def test_grpc_own_line_about_a_proxy_url_it_cannot_parse_holds_no_part_of_it(tmp_path, server, url):  # noqa: F811
    """gRPC's URI::Parse refuses these values and http_proxy_mapper.cc logs "cannot parse value of 'http_proxy' env
    var. Error: ... Could not parse 'query string' from uri '<the whole value>'" on stderr, once for every connection
    it tries. gRPC goes direct for them, so giving the channel grpc.enable_http_proxy=0 for a value gRPC cannot parse
    (HttpProxyMapper::MapName returns before reading the variable) changes no route and keeps the line out."""
    _, stderr, _ = run_child(tmp_path, f"grpc://{NAME}:{server.port}", {"https_proxy": url.format(port=refused_port())},
                             timeout=2.0)
    assert not any(piece in stderr for piece in ("alice", "al_ice", "s3", "cr3t")), stderr


@needs_server
@pytest.mark.parametrize("url, pieces", [
    ("http://alice:s%33/cr3t@127.0.0.1:{port}", ("alice", "s3")),
    ("http://alice:s3@cr/3t@127.0.0.1:{port}", ("cr",)),
    ("http://alice@corp:s3/cr3t@127.0.0.1:{port}", ("corp", "s3")),
], ids=["percent-encoded-before-slash", "at-then-slash", "at-in-user-then-slash"])
def test_the_part_grpc_takes_for_a_host_is_cut_as_grpc_computes_it(tmp_path, server, url, pieces):  # noqa: F811
    """gRPC's URI::Parse ends the authority at the first '/', '?' or '#', takes the host after the LAST '@' of what is
    left and percent-decodes it; it says "errors resolving <that host>". The cut looks for the raw text before the
    value's last '@' cut at its first '/', '?' or '#', so it misses "alice:s3" decoded from "alice:s%33", "cr" after an
    '@' in the password, and "corp:s3" after an '@' in the user: each is in sender.last_error and in the sender's
    lines. Fix: compute what gRPC computes (authority to the first '/', '?' or '#', split at its last '@', the host
    half raw and percent-decoded) and cut that."""
    found, stderr, _ = run_child(tmp_path, f"grpc://{NAME}:{server.port}",
                                 {"https_proxy": url.format(port=refused_port())}, timeout=2.0)
    told = "\n".join(line for line in stderr.splitlines() if "tensorquill:" in line)
    assert not any(piece in found["error"] or piece in told for piece in pieces), (found["error"], told)


CHILD = """
import json, sys, time
from tensorquill.flight import FlightSender
path, endpoint = sys.argv[1:3]
sender = FlightSender(path, endpoint, "run-u", 0, backoff_cap=0.5)
time.sleep(1.0)
sender.close(2.0)
print(json.dumps({"type": type(sender.last_error).__name__}))
"""


def test_a_file_that_cannot_be_read_stays_so_when_its_path_holds_the_proxy_user(tmp_path):
    """A proxy URL with a user only (http://alice@proxy, which gRPC sends as Proxy-Authorization and never prints)
    makes the cut take "alice" out of any error, and a LocalFileUnreadable whose path holds it (a home folder named
    for the user) becomes a ConnectionError: the outage line then says streaming is failing instead of that the file
    cannot be read, and close() waits its whole timeout for a file it cannot read."""
    if os.geteuid() == 0:
        pytest.skip("root reads a file of mode 000")
    folder = tmp_path / "alice"
    folder.mkdir()
    path = folder / "run-u.rank0.jsonl"
    path.write_text(json.dumps({"schema_version": 1, "run_id": "run-u", "rank": 0, "step": 0, "ts": 1.0}) + "\n")
    path.chmod(0)
    try:
        done = subprocess.run([sys.executable, "-c", CHILD, str(path), f"grpc://{NAME}:{refused_port()}"],
                              env=environment_without_proxies(SOURCE, TENSORQUILL_TOKEN=TOKEN,
                                                              https_proxy=f"http://alice@127.0.0.1:{refused_port()}"),
                              capture_output=True, text=True, timeout=60, cwd=tmp_path)
    finally:
        path.chmod(0o600)
    assert json.loads(done.stdout.strip().splitlines()[-1])["type"] == "LocalFileUnreadable", done.stderr


TRIGGER = """
import json, sys
from pathlib import Path
from tensorquill.evidence import watch
from tensorquill.trigger import Trigger
source, url = Path(sys.argv[1]), sys.argv[2]
with open(source, "w", encoding="utf-8") as file:
    for step in range(40):
        file.write(json.dumps({"run_id": "run-t", "rank": 0, "attempt": 1, "step": step,
                               "grad_norm": "nan" if step == 30 else 1.0}) + chr(10))
said = []
trigger = Trigger(webhook=url, attempts=1, log=said.append)
watch(source, interval=0.0, polls=3, trigger=trigger)
trigger.close(wait=5)
print(json.dumps({"deliveries": [delivery["webhook"] for delivery in trigger.deliveries], "said": said}))
"""


def test_the_trigger_says_no_part_of_a_proxy_url_urllib_cannot_read(tmp_path):
    """Outside the diff, asked for by the review: urllib's ProxyHandler raises ValueError("proxy URL with no
    authority: 'http:/alice:s3cr3t@...'") for a value with one slash, and Trigger._post words any exception as
    "could not be reached: <its text>", into the trigger's line and the delivery's kept error."""
    source = tmp_path / "run-t.rank0.jsonl"
    done = subprocess.run([sys.executable, "-c", TRIGGER, str(source), f"http://{NAME}:9/hook"], cwd=tmp_path,
                          env=environment_without_proxies(SOURCE, http_proxy="http:/alice:s3cr3t@127.0.0.1:3128"),
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    said = done.stdout + done.stderr + "".join(p.read_text(errors="replace") for p in tmp_path.rglob("*")
                                               if p.is_file() and p != source)
    assert "s3cr3t" not in said and "alice" not in said, said


@needs_server
def test_a_loopback_endpoint_is_not_sent_through_the_address_proxy(tmp_path, server):  # noqa: F811
    """Outside the diff: gRPC's HttpProxyMapper::MapAddress reads GRPC_ADDRESS_HTTP_PROXY and
    GRPC_ADDRESS_HTTP_PROXY_ENABLED_ADDRESSES and does not ask grpc.enable_http_proxy, so a loopback endpoint goes
    through that proxy whatever _no_proxy_for_loopback gives, and proxy_named names nothing."""
    with ConnectProxy(route_to="127.0.0.1") as proxy:
        found, _, _ = run_child(tmp_path, f"grpc://127.0.0.1:{server.port}",
                                {"GRPC_ADDRESS_HTTP_PROXY": proxy.address,
                                 "GRPC_ADDRESS_HTTP_PROXY_ENABLED_ADDRESSES": "127.0.0.1/32"})
        assert proxy.lines == [], proxy.lines
