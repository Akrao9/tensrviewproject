"""Flight must stop producing batches when close runs out of time, even during process exit."""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("pyarrow.flight")
from tensorquill import flight_sender as fs


@pytest.mark.parametrize("stage", ["resume", "schema"])
def test_no_new_arrow_call_after_timeout(tmp_path, monkeypatch, stage):
    started, resume = threading.Event(), threading.Event()
    attempts = []

    def delay(*args):
        started.set()
        resume.wait(5)
        return 0

    def schema():
        attempts.append(True)
        raise AssertionError("Arrow was entered after close timed out")

    if stage == "resume":
        monkeypatch.setattr(fs.FlightSender, "_resume", delay)
        monkeypatch.setattr(fs, "flight_schema", schema)
    else:
        monkeypatch.setattr(fs, "flight_schema", delay)
        monkeypatch.setattr(fs, "sent_schema", schema)
    path = tmp_path / "r.jsonl"
    path.write_text('{}\n')
    sender = fs.FlightSender(path, "grpc://127.0.0.1:1", "r")
    try:
        assert started.wait(5)
        assert not sender.close(0.01)
    finally:
        resume.set()
        sender._thread.join(5)
    assert not sender._thread.is_alive()
    assert attempts == []


def test_close_during_hold_does_not_open_a_stream(tmp_path, monkeypatch):
    attempts = []
    monkeypatch.setattr(fs.FlightSender, "_stream", lambda self: attempts.append(True))
    sender = fs.FlightSender(tmp_path / "r.jsonl", "grpc://127.0.0.1:1", "r", hold=threading.Event())
    sender.close(0)
    sender._thread.join(2)
    assert not sender._thread.is_alive()
    assert attempts == []


def test_deadline_during_buffer_creation_prevents_write(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.flight as flight

    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    writes = []
    original = pa.py_buffer

    def delay(metadata):
        entered.set()
        release.wait(5)
        return original(metadata)

    class Call:
        def do_put(self, *args):
            return self, self

        def read(self):
            closed.wait(5)

        def write_with_metadata(self, *args):
            writes.append(True)

        def close(self):
            closed.set()

    monkeypatch.setattr(flight, "FlightClient", lambda *args, **kwargs: Call())
    monkeypatch.setattr(pa, "py_buffer", delay)
    path = tmp_path / "r.jsonl"
    path.write_text('{"run_id":"r","rank":0,"step":0,"loss":1.0}\n')
    sender = fs.FlightSender(path, "grpc://127.0.0.1:1", "r", batch_steps=1)
    try:
        assert entered.wait(5)
        assert not sender.close(0.01)
    finally:
        release.set()
        sender._thread.join(5)
    assert not sender._thread.is_alive()
    assert closed.is_set()
    assert not writes


def _child(script, path):
    env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
    env["PYTHONPATH"] = str(Path(fs.__file__).resolve().parents[1])
    return subprocess.run([sys.executable, "-c", script, str(path)], env=env, capture_output=True,
                          text=True, timeout=20)


def test_exit_drains_in_flight_work_after_close_timeout(tmp_path):
    marker = tmp_path / "drained"
    done = _child("""
import sys, threading, time
from pathlib import Path
from tensorquill.flight_sender import FlightSender
path = Path(sys.argv[1])
entered = threading.Event()
class Slow(FlightSender):
    def _stream(self):
        entered.set()
        self._closing.wait(5)
        time.sleep(0.10)
        path.write_text("finished")
sender = Slow(path, "grpc://127.0.0.1:1", "r")
assert entered.wait(5)
sender.close(0.01)
sys.exit(17)
""", marker)
    assert done.returncode == 17, done.stderr
    assert marker.read_text() == "finished"


def test_immediate_exit_with_unresolvable_endpoint(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text('{"schema_version":1,"run_id":"r","rank":0,"step":0,"ts":1.0}\n')
    for delay in [0, 0.002, 0.02, 0.1, 0.25, 2.0]:
        done = _child(f"""
import sys
from tensorquill.flight_sender import FlightSender
sender = FlightSender(sys.argv[1], "grpc://tensorquill-remote.invalid:41495", "r",
                      backoff_base=0.001, backoff_cap=0.02, batch_steps=1)
assert not sender.close({delay})
""", path)
        assert done.returncode == 0, (delay, done.returncode, done.stderr)


def test_native_helper_cannot_hold_exit_open(tmp_path):
    done = _child("""
import sys, threading
from tensorquill import _flight_shutdown as shutdown
shutdown.install()
shutdown.EXIT_DRAIN_SECONDS = 0.15
shutdown.start_helper(threading.Thread(target=threading.Event().wait, daemon=True))
sys.exit(23)
""", tmp_path)
    assert done.returncode == 23, done.stderr


def test_exit_waits_for_closer_after_sender_returns(tmp_path):
    marker = tmp_path / "closer"
    done = _child("""
import sys, threading, time
from pathlib import Path
from tensorquill import _flight_shutdown as shutdown
from tensorquill.flight_sender import FlightSender
path = Path(sys.argv[1])
entered = threading.Event()
def finish():
    time.sleep(0.12)
    path.write_text("closed")
class Slow(FlightSender):
    def _stream(self):
        shutdown.start_helper(threading.Thread(target=finish, daemon=True))
        entered.set()
sender = Slow(path, "grpc://127.0.0.1:1", "r")
assert entered.wait(5)
sender.close(0.01)
""", marker)
    assert done.returncode == 0, done.stderr
    assert marker.read_text() == "closed"


def test_exit_finishes_native_do_put_when_peer_never_completes_handshake(tmp_path):
    marker = tmp_path / "finished"
    done = _child("""
import atexit, socket, sys
from pathlib import Path
from tensorquill.flight_sender import FlightSender
marker = Path(sys.argv[1])
path = marker.with_suffix(".jsonl")
path.write_text('{"run_id":"r","rank":0,"step":0,"loss":1.0}\\n')
listener = socket.socket()
listener.bind(("127.0.0.1", 0))
listener.listen()
listener.settimeout(8)
def after_drain():
    if not sender._thread.is_alive():
        marker.write_text("done")
    peer.close()
    listener.close()
    sender._thread.join(3)
atexit.register(after_drain)
sender = FlightSender(path, f"grpc://127.0.0.1:{listener.getsockname()[1]}", "r", batch_steps=1)
peer, _ = listener.accept()
assert not sender.close(0.01)
sys.exit(19)
""", marker)
    assert done.returncode == 19, done.stderr
    assert marker.exists(), done.stderr


def test_the_connect_bound_doubles_after_a_connect_that_ran_out_of_time_and_not_after_one_refused(tmp_path, monkeypatch):
    """A link whose handshake is slower than the starting bound must still be reached: the bound doubles, up to the
    cap, after a stream that got no answer and lasted its bound; a connection refused at once leaves it; a closing
    sender gives the starting bound again."""
    import pyarrow.flight as flight

    monkeypatch.setattr(fs._flight_shutdown, "CONNECT_SECONDS", 0.05)
    monkeypatch.setattr(fs._flight_shutdown, "CONNECT_MAX_SECONDS", 0.2)
    bounds, slow, quick_seen, slow_seen = [], [False], threading.Event(), threading.Event()

    class Client:
        def __init__(self, location, **kwargs):
            options = dict(kwargs["generic_options"])
            bounds.append((options["grpc.dns_ares_query_timeout"], options["grpc.min_reconnect_backoff_ms"]))

        def do_put(self, *args):
            if slow[0]:
                time.sleep(bounds[-1][0] / 1000 + 0.01)
                if bounds[-2:] == [(200, 200), (200, 200)]:
                    slow_seen.set()
            elif len(bounds) >= 4:
                quick_seen.set()
            raise flight.FlightUnavailableError("no route")

        def close(self):
            pass

    monkeypatch.setattr(flight, "FlightClient", Client)
    path = tmp_path / "r.jsonl"
    path.write_text('{"run_id":"r","rank":0,"step":0,"loss":1.0}\n')
    sender = fs.FlightSender(path, "grpc://127.0.0.1:1", "r", batch_steps=1, backoff_base=0.001, backoff_cap=0.001)
    try:
        assert quick_seen.wait(10)
        assert set(bounds) == {(50, 50)}
        start = len(bounds)
        slow[0] = True
        assert slow_seen.wait(10)
        grown = [b for b in bounds[start:] if b != (50, 50)]
        assert grown[:3] == [(100, 100), (200, 200), (200, 200)]
        slow[0] = False
    finally:
        sender.close(0.2)
        sender._thread.join(5)
    assert not sender._thread.is_alive()
    assert bounds[-1] == (50, 50)


def test_the_connect_bound_returns_to_its_start_once_the_server_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(fs.FlightSender, "_stream", lambda self: None)
    sender = fs.FlightSender(tmp_path / "r.jsonl", "grpc://127.0.0.1:1", "r")
    sender._thread.join(10)
    start = float(fs._flight_shutdown.CONNECT_SECONDS)
    sender._connecting = (time.monotonic() - 10 * start, start)
    sender._note_connect()
    assert sender._connect_seconds == 2 * start and sender._connecting is None
    sender._connecting = (time.monotonic(), 2 * start)
    sender._note_connect()
    assert sender._connect_seconds == 2 * start
    sender._connecting = (time.monotonic() - 100 * start, 16 * start)
    sender._note_connect()
    assert sender._connect_seconds == float(fs._flight_shutdown.CONNECT_MAX_SECONDS)
    sender._progress = True
    sender._connecting = (time.monotonic() - 100 * start, 16 * start)
    sender._note_connect()
    assert sender._connect_seconds == start


def test_exit_stops_a_heartbeat_and_waits_for_its_beat(tmp_path):
    """A heartbeat never closed, or one whose close gave up after 2 seconds, is inside an Arrow call of its own at
    exit: the exit wait tells it to stop and waits for the beat under way."""
    marker = tmp_path / "beat"
    done = _child("""
import sys, threading, time
from pathlib import Path
from tensorquill.flight_heartbeat import Heartbeat
path = Path(sys.argv[1])
entered = threading.Event()
class Slow(Heartbeat):
    def _beat(self, flight, client, headers, timeout):
        entered.set()
        self._stopped.wait(5)
        time.sleep(0.10)
        path.write_text("finished")
        return None
beat = Slow("grpc://127.0.0.1:1", "r", 0, token="t")
assert entered.wait(8)
sys.exit(17)
""", marker)
    assert done.returncode == 17, done.stderr
    assert marker.read_text() == "finished"
