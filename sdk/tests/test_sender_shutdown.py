"""Flight must stop producing batches when close runs out of time, even during process exit."""
import json
import os
import socket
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


def _child(script, path, timeout=30):
    env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
    env["PYTHONPATH"] = str(Path(fs.__file__).resolve().parents[1])
    return subprocess.run([sys.executable, "-c", script, str(path)], env=env, capture_output=True,
                          text=True, timeout=timeout)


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
    sender gives the starting bound again. The close waits for a quick attempt first: closed while a slow call was
    under way, the deadline passed inside that call and no closing client was made (1 run of 120 under load)."""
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
        quick_seen.clear()
        slow[0] = False
        assert quick_seen.wait(10)
    finally:
        sender.close(2.0)
        sender._thread.join(5)
    assert not sender._thread.is_alive()
    assert bounds[-1] == (50, 50)


def test_the_connect_bound_returns_to_its_start_once_the_server_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(fs.FlightSender, "_stream", lambda self: None)
    sender = fs.FlightSender(tmp_path / "r.jsonl", "grpc://127.0.0.1:1", "r")
    sender._thread.join(10)
    import pyarrow.flight as flight

    start = float(fs._flight_shutdown.CONNECT_SECONDS)
    unreached = flight.FlightUnavailableError("failed to connect to all addresses")
    sender._connecting = (time.monotonic() - 10 * start, start)
    sender._note_connect(unreached)
    assert sender._connect_seconds == 2 * start and sender._connecting is None
    sender._connecting = (time.monotonic(), 2 * start)
    sender._note_connect(unreached)
    assert sender._connect_seconds == 2 * start
    sender._connecting = (time.monotonic() - 100 * start, 2 * start)
    sender._note_connect(flight.FlightServerError("an error the server sent"))
    assert sender._connect_seconds == 2 * start
    sender._connecting = (time.monotonic() - 100 * start, 16 * start)
    sender._note_connect(flight.FlightTimedOutError("deadline"))
    assert sender._connect_seconds == float(fs._flight_shutdown.CONNECT_MAX_SECONDS)
    sender._life = {"acks": 1}
    sender._connecting = (time.monotonic() - 100 * start, 16 * start)
    sender._note_connect(unreached)
    assert sender._connect_seconds == start
    sender._life = None
    sender._connect_seconds = 8 * start
    sender._progress = True
    sender._connecting = (time.monotonic() - 100 * start, 8 * start)
    sender._note_connect(unreached)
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


def test_connect_progression_and_exit_budget_constants(tmp_path, monkeypatch):
    """Adaptive connect timeout starts at 2 s, progresses 2 -> 4 -> 8 s, and caps at 8 s; exit drain defaults to
    5 s normally and 17 s at most."""
    import pyarrow.flight as flight

    from tensorquill import _flight_shutdown as shutdown
    from tensorquill import flight_heartbeat as fh

    assert shutdown.CONNECT_SECONDS == 2
    assert shutdown.CONNECT_MAX_SECONDS == 8
    assert shutdown.EXIT_DRAIN_SECONDS == 5.0
    assert shutdown.EXIT_DRAIN_MAX_SECONDS == 17.0
    assert fh.BEAT_TIMEOUT_SECONDS == 10.0

    monkeypatch.setattr(fs.FlightSender, "_stream", lambda self: None)
    sender = fs.FlightSender(tmp_path / "r.jsonl", "grpc://127.0.0.1:1", "r")
    sender._thread.join(10)
    seen = [sender._connect_seconds]
    for _ in range(3):
        bound = sender._connect_seconds
        sender._connecting = (time.monotonic() - bound - 0.1, bound)
        sender._note_connect(flight.FlightUnavailableError("failed to connect to all addresses"))
        seen.append(sender._connect_seconds)
    assert seen == [2.0, 4.0, 8.0, 8.0]


def test_drain_budget_uses_remaining_time_of_senders_and_heartbeats():
    """The shared exit budget stays at 5 s when no active connection needs more, extends to cover the longest
    remaining wait reported by workers plus slack, and caps at 17 s."""
    from tensorquill import _flight_shutdown as shutdown

    class FakeWorker:
        def __init__(self, wait):
            self._wait = wait

        def exit_wait(self, now):
            return self._wait

    now = 100.0
    assert shutdown._drain_budget([], now) == 5.0
    assert shutdown._drain_budget([FakeWorker(None), FakeWorker(None)], now) == 5.0
    assert shutdown._drain_budget([FakeWorker(2.0)], now) == 5.0
    assert shutdown._drain_budget([FakeWorker(7.5)], now) == pytest.approx(8.5)
    assert shutdown._drain_budget([FakeWorker(16.0)], now) == pytest.approx(17.0)
    assert shutdown._drain_budget([FakeWorker(30.0)], now) == pytest.approx(17.0)
    assert shutdown._drain_budget([FakeWorker(3.0), FakeWorker(9.0)], now) == pytest.approx(10.0)
    assert shutdown._drain_budget([FakeWorker(6.0), FakeWorker(12.0), FakeWorker(9.5)], now) == pytest.approx(13.0)


def test_heartbeat_exit_deadline_accounts_for_capture_stopped_last_beat(monkeypatch):
    """A heartbeat with an unsent capture-stopped state includes LAST_BEAT_SECONDS in its reported exit wait."""
    from tensorquill import flight_heartbeat as fh

    monkeypatch.setattr(fh.Heartbeat, "_run", lambda self: None)
    beat = fh.Heartbeat("grpc://127.0.0.1:1", "r", 0, token="t")
    beat._thread.join(5)
    assert beat.exit_wait(100.0) is None
    beat._call_deadline = 200.0
    assert beat.exit_wait(100.0) == 100.0
    beat.capture_stopped = "sink_error"
    assert beat.exit_wait(100.0) == pytest.approx(100.0 + fh.LAST_BEAT_SECONDS)
    beat._sending_last = True
    assert beat.exit_wait(100.0) == 100.0
    beat._sending_last = False
    beat._stop_told = True
    assert beat.exit_wait(100.0) == 100.0
    beat._call_deadline = None
    beat._stop_told = False
    assert beat.exit_wait(100.0) == pytest.approx(fh.LAST_BEAT_SECONDS)


def test_exit_drains_stalled_senders_and_heartbeat_beyond_five_seconds(tmp_path):
    """Against a peer that accepts and never speaks HTTP/2, exit waits for the remaining time of both grown
    senders and an in-flight 10-second heartbeat so zero Arrow worker threads survive."""
    marker = tmp_path / "drained"
    done = _child("""
import atexit, json, socket, sys, threading, time
from pathlib import Path
from tensorquill.flight_heartbeat import Heartbeat
from tensorquill.flight_sender import FlightSender

marker = Path(sys.argv[1])
listener = socket.socket()
listener.bind(("127.0.0.1", 0))
listener.listen(64)
port = listener.getsockname()[1]
peers = []
stop_accept = threading.Event()

def accept_all():
    listener.settimeout(0.2)
    while not stop_accept.is_set():
        try:
            conn, _ = listener.accept()
            peers.append(conn)
        except OSError:
            pass

accepter = threading.Thread(target=accept_all, daemon=True)
accepter.start()

senders = []
beat = None

def after_drain():
    alive = [t.name for t in threading.enumerate()
             if t.name.startswith(("tensorquill-flight-", "tensorquill-heartbeat-")) and t.is_alive()]
    marker.write_text(json.dumps({
        "alive": alive,
        "senders_alive": sum(1 for s in senders if s._thread.is_alive()),
        "beat_alive": bool(beat is not None and beat._thread.is_alive()),
    }))
    stop_accept.set()
    for p in peers:
        try:
            p.close()
        except OSError:
            pass
    listener.close()

atexit.register(after_drain)
for i in range(5):
    p = marker.with_name(f"r{i}.jsonl")
    p.write_text(f'{{"run_id":"r","rank":{i},"step":0,"loss":1.0}}\\n')
    senders.append(FlightSender(p, f"grpc://127.0.0.1:{port}", "r", rank=i, batch_steps=1,
                                backoff_base=0.05, backoff_cap=0.1))
beat = Heartbeat(f"grpc://127.0.0.1:{port}", "r", 0, token="t")
time.sleep(2.6)
for s in senders:
    s.close(0.01)
sys.exit(19)
""", marker, timeout=30)
    assert done.returncode == 19, done.stderr
    result = json.loads(marker.read_text())
    assert result == {"alive": [], "senders_alive": 0, "beat_alive": 0}, result


def test_exit_drains_sender_at_max_connect_bound(tmp_path):
    """A sender whose connect bound has reached the 8-second cap finishes its active handshake inside the
    extended exit wait with zero surviving threads."""
    marker = tmp_path / "max_bound"
    done = _child("""
import atexit, json, socket, sys, threading, time
from pathlib import Path
from tensorquill import _flight_shutdown as shutdown
from tensorquill.flight_sender import FlightSender

marker = Path(sys.argv[1])
path = marker.with_suffix(".jsonl")
path.write_text('{"run_id":"r","rank":0,"step":0,"loss":1.0}\\n')
listener = socket.socket()
listener.bind(("127.0.0.1", 0))
listener.listen(8)
port = listener.getsockname()[1]
peers = []
accepted = threading.Event()
stop_accept = threading.Event()

def accept_all():
    listener.settimeout(0.2)
    while not stop_accept.is_set():
        try:
            conn, _ = listener.accept()
            peers.append(conn)
            accepted.set()
        except OSError:
            pass

threading.Thread(target=accept_all, daemon=True).start()
sender = None

def after_drain():
    alive = [t.name for t in threading.enumerate()
             if t.name.startswith("tensorquill-flight-") and t.is_alive()]
    marker.write_text(json.dumps({"alive": alive, "sender_alive": bool(sender and sender._thread.is_alive())}))
    stop_accept.set()
    for p in peers:
        try:
            p.close()
        except OSError:
            pass
    listener.close()

atexit.register(after_drain)
hold = threading.Event()
sender = FlightSender(path, f"grpc://127.0.0.1:{port}", "r", batch_steps=1, hold=hold)
sender._connect_seconds = float(shutdown.CONNECT_MAX_SECONDS)
hold.set()
assert accepted.wait(5)
assert not sender.close(0.01)
sys.exit(21)
""", marker, timeout=30)
    assert done.returncode == 21, done.stderr
    result = json.loads(marker.read_text())
    assert result == {"alive": [], "sender_alive": False}, result


@pytest.mark.parametrize("delay_seconds", [2.5, 5.0])
def test_slow_handshake_proxy_connects_and_stores_all_rows(tmp_path, delay_seconds):
    """Adaptive 2 -> 4 -> 8 s connect bounds let a live sender reach a server whose handshake is delayed by
    2.5 s (second attempt) or 5.0 s (third attempt) and close cleanly."""
    from flight_fake_server import ProofServer

    class Server(ProofServer):
        def do_action(self, context, action):
            return iter(())

    server = Server()
    server_port = server.port
    proxy = socket.socket()
    proxy.bind(("127.0.0.1", 0))
    proxy.listen(32)
    proxy_port = proxy.getsockname()[1]
    stop_proxy = threading.Event()
    sockets = []

    def pipe(src, dst):
        try:
            while not stop_proxy.is_set():
                data = src.recv(65536)
                if not data:
                    break
                dst.sendall(data)
        except OSError:
            pass
        finally:
            for s in (src, dst):
                try:
                    s.close()
                except OSError:
                    pass

    def handle(client_sock):
        if stop_proxy.wait(delay_seconds):
            client_sock.close()
            return
        try:
            upstream = socket.create_connection(("127.0.0.1", server_port), timeout=5)
        except OSError:
            client_sock.close()
            return
        sockets.extend((client_sock, upstream))
        threading.Thread(target=pipe, args=(client_sock, upstream), daemon=True).start()
        threading.Thread(target=pipe, args=(upstream, client_sock), daemon=True).start()

    def serve_proxy():
        proxy.settimeout(0.2)
        while not stop_proxy.is_set():
            try:
                client_sock, _ = proxy.accept()
            except OSError:
                continue
            sockets.append(client_sock)
            threading.Thread(target=handle, args=(client_sock,), daemon=True).start()

    threading.Thread(target=serve_proxy, daemon=True).start()
    path = tmp_path / f"slow-{delay_seconds}.jsonl"
    path.write_text('{"run_id":"r","rank":0,"step":0,"loss":1.0}\n'
                    '{"run_id":"r","rank":0,"step":1,"loss":0.9}\n')
    try:
        sender = fs.FlightSender(path, f"grpc://127.0.0.1:{proxy_port}", "r",
                                 batch_steps=1, batch_seconds=0.1, backoff_base=0.05, backoff_cap=0.1)
        from tensorquill.flight_heartbeat import Heartbeat
        heartbeat = Heartbeat(f"grpc://127.0.0.1:{proxy_port}", "r", 0, token="t")
        heartbeat.counter = lambda: 1
        deadline = time.monotonic() + 25.0
        while (sender.acked_offset < path.stat().st_size or heartbeat.sent < 1) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert sender.close(5.0)
        heartbeat.close()
        assert not sender._thread.is_alive()
        assert not heartbeat._thread.is_alive()
        assert sender.acked_offset == path.stat().st_size
        assert heartbeat.sent >= 1
    finally:
        stop_proxy.set()
        proxy.close()
        for s in sockets:
            try:
                s.close()
            except OSError:
                pass
        server.shutdown()


def test_healthy_connection_shutdown_latency_stays_fast(tmp_path):
    """A healthy connection finishes inside close() and exits without waiting for the exit drain budget."""
    from flight_fake_server import ProofServer

    class Server(ProofServer):
        def do_action(self, context, action):
            return iter(())

    server = Server()
    marker = tmp_path / "healthy"
    path = tmp_path / "r.jsonl"
    path.write_text('{"run_id":"r","rank":0,"step":0,"loss":1.0}\n')
    try:
        t0 = time.monotonic()
        done = _child(f"""
import json, sys, time
from pathlib import Path
from tensorquill.flight_heartbeat import Heartbeat
from tensorquill.flight_sender import FlightSender

path = Path(sys.argv[1])
sender = FlightSender(path, "grpc://127.0.0.1:{server.port}", "r", batch_steps=1, batch_seconds=0.05)
beat = Heartbeat("grpc://127.0.0.1:{server.port}", "r", 0, token="t")
beat.counter = lambda: 1
deadline = time.monotonic() + 5.0
while (sender.acked_offset < path.stat().st_size or beat.sent < 1) and time.monotonic() < deadline:
    time.sleep(0.02)
t_close = time.monotonic()
ok = sender.close(5.0)
beat.close()
Path({str(marker)!r}).write_text(json.dumps({{"ok": ok, "sent": beat.sent, "close_s": time.monotonic() - t_close}}))
""", path, timeout=15)
        elapsed = time.monotonic() - t0
        assert done.returncode == 0, done.stderr
    finally:
        server.shutdown()
    info = json.loads(marker.read_text())
    assert info["ok"] is True
    assert info["sent"] >= 1
    assert info["close_s"] < 1.5
    assert elapsed < 4.0
