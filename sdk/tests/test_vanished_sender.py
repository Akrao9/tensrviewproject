"""A sender that goes away without closing its connection, as a host cut off from the network or powered off does,
or a process stopped whole: the server's keepalive (an HTTP/2 PING after --keepalive-seconds with nothing read,
answered within --keepalive-timeout-seconds) finds it gone, and its stream ends as a stream whose connection closed
does, so the rank reads reconnecting and then lost. A sender that is there but sends nothing for a while answers the
PINGs from its gRPC library's own threads and keeps its stream. Before Dec 1, 2026 the server set no keepalive: such
a stream stayed open, the rank unresponsive, for as long as one waited.

Every test here runs the real binary (TENSORQUILL_SERVER_BIN, or the newest build under server/target), with a
keepalive of 1 s and 1 s so that a test takes seconds. Across Docker hosts, a cut network and a killed host are
sdk/examples/multi_host_check.py's rows 3 and 4b.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

flight = pytest.importorskip("pyarrow.flight")
import pyarrow as pa  # noqa: E402

import tensorquill  # noqa: E402
from conftest import ProofSource  # noqa: E402
from tensorquill.flight import SCHEMA_VERSION, offset_path, read_offset, records_to_batch, sent_schema  # noqa: E402
from test_flight_e2e import BINARY, Server, stored_records  # noqa: E402

pytestmark = pytest.mark.skipif(BINARY is None, reason="tensorquill-server is not built")

KEEPALIVE = ("--keepalive-seconds", "1", "--keepalive-timeout-seconds", "1")
WATCH = ("--silent-seconds", "3", "--silent-factor", "0", "--watchdog-seconds", "0.2", "--flush-seconds", "0.2")


def _entry(run_dir: Path) -> dict:
    status = tensorquill.evidence.read_watchdog(run_dir / "watchdog.json")
    ranks = (status or {}).get("ranks") or []
    return ranks[0] if ranks else {}


def _until(what: str, ready, seconds: float):
    deadline = time.monotonic() + seconds
    while True:
        value = ready()
        if value:
            return value
        if time.monotonic() > deadline:
            raise AssertionError(f"{what}: not within {seconds} s")
        time.sleep(0.1)


_TRAINS = """
import sys, time
from pathlib import Path
import torch, tensorquill
model = torch.nn.Linear(4, 2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
stop = Path(sys.argv[2])
with tensorquill.init(model, run_id="stopped", every=5, endpoint=sys.argv[1], heartbeat_seconds=0.2) as session:
    step = 0
    while not stop.exists():
        optimizer.zero_grad()
        model(torch.randn(8, 4)).sum().backward()
        optimizer.step()
        step += 1
        time.sleep(0.02)
print(step, flush=True)
"""


def test_a_sender_stopped_whole_is_dropped_then_lost_and_sends_again_from_its_offset_when_it_goes_on(tmp_path):
    """SIGSTOP stops every thread of the sender, its gRPC library's too, and its kernel still holds the connection:
    no FIN, no RST. Stopped for longer than the keepalive's interval and timeout, it is found gone; at SIGCONT it
    finds its connection closed, opens another and sends from its saved offset: nothing lost, nothing doubled."""
    server = Server(tmp_path / "store", 0, *KEEPALIVE, *WATCH)
    run_dir = tmp_path / "store" / "runs" / "stopped"
    stop = tmp_path / "stop"
    child = subprocess.Popen([sys.executable, "-c", _TRAINS, server.endpoint, str(stop)], cwd=tmp_path,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        _until("the rank active", lambda: _entry(run_dir).get("state") == "active"
               and (_entry(run_dir).get("last_step") or 0) >= 20, 60)
        child.send_signal(signal.SIGSTOP)
        stopped = time.monotonic()
        dropped = _until("the stream dropped", lambda: (lambda e: e if e.get("stream") == "dropped" else None)(
            _entry(run_dir)), 15)
        found = time.monotonic() - stopped
        assert dropped["state"] in ("reconnecting", "lost") and "ended" not in dropped, dropped
        lost = _until("the rank lost", lambda: (lambda e: e if e.get("state") == "lost" else None)(_entry(run_dir)), 15)
        status = tensorquill.evidence.read_watchdog(run_dir / "watchdog.json")
        assert [(i["kind"], i["assessment"]) for i in status["incidents"]] == [("job_stalled", "lost_connection")], status
        child.send_signal(signal.SIGCONT)
        resumed_from = lost["last_step"]
        back = _until("the rank stepping again", lambda: (lambda e: e if e.get("state") == "active" and e.get("stream")
                      == "open" and (e.get("last_step") or 0) > resumed_from + 20 else None)(_entry(run_dir)), 60)
        assert "ended" not in back, back
        stop.touch()
        out, err = child.communicate(timeout=60)
        assert child.returncode == 0, err
    finally:
        if child.poll() is None:
            child.send_signal(signal.SIGCONT)
            child.kill()
            child.wait(20)
        server_code = server.terminate()
    assert server_code == 0
    # The interval (1 s), then the timeout (1 s); the watchdog writes the status every 0.2 s.
    assert 1.0 <= found < 10.0, found
    [path] = sorted((tmp_path / "tensorquill-out").glob("stopped.rank0.jsonl"))
    written = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    written = [(r.get("attempt"), r["step"]) for r in written if "seq" not in r]
    stored = [(r.get("attempt"), r["step"]) for r in stored_records(tmp_path / "store", "stopped") if r.get("seq") is None]
    assert sorted(stored) == sorted(written) and len(set(stored)) == len(stored), (len(stored), len(written))
    assert read_offset(offset_path(path)) == path.stat().st_size
    assert _entry(run_dir)["state"] == "finished"


def test_a_sender_that_sends_nothing_for_a_while_keeps_its_stream(tmp_path):
    """A pyarrow client neither writes nor reads its stream for six times the keepalive's interval and timeout, as a
    rank in a long evaluation or held in a Python debugger leaves its sender: its gRPC library answers the PINGs on
    its own threads, the stream stays open, and a batch sent after is acknowledged on it."""
    server = Server(tmp_path / "store", 0, *KEEPALIVE, *WATCH, "--flush-steps", "1")
    try:
        client = flight.FlightClient(server.endpoint)
        writer, reader = client.do_put(flight.FlightDescriptor.for_path("runs", "quiet", "rank=0"), sent_schema())
        source = ProofSource("quiet")

        def send(steps: list[int], offset: int) -> int:
            records = [{"schema_version": 1, "run_id": "quiet", "rank": 0, "attempt": 0, "step": step, "ts": float(step),
                        "grad_norm": 1.0, "lr": [0.1]} for step in steps]
            batch, proof = source.prove(records_to_batch(records), offset)
            metadata = {"schema_version": SCHEMA_VERSION, "run_id": "quiet", "rank": 0, "min_step": min(steps),
                        "max_step": max(steps), "end_byte_offset": offset, "end_version": 1, **proof}
            writer.write_with_metadata(batch, pa.py_buffer(json.dumps(metadata).encode()))
            return int(json.loads(reader.read().to_pybytes())["end_byte_offset"])

        assert send([0, 1], 100) == 100
        time.sleep(12)
        assert _entry(tmp_path / "store" / "runs" / "quiet").get("stream") == "open"
        assert send([2], 200) == 200
        writer.done_writing()
        writer.close()
        client.close()
    finally:
        assert server.terminate() == 0
