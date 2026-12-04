"""A heartbeat or a stream that the server closes at its `--max-connections` cap is said once, kept as
`last_error` read as what it is (`ConnectionClosedAtOnce`), and tried again until a place is free.

A tensorquill-server closes a Flight connection past its cap as soon as it accepts it, before HTTP/2 begins, and says
so only on its own stderr. Before Dec 4, 2026 a heartbeat closed there failed with no word and no `last_error` (the
server's README said so), so the server could not tell the rank alive from frozen and nothing on the training side
said why; a stream closed there was said with gRPC's own text ("failed to connect to all addresses ... Socket
closed") as its `last_error`, which reads as a server that is down. The real binary is started with
`--max-connections 1` and a plain Flight client holds the one place; nothing here raises into training, also with
warnings as errors
(`nothing_said`).
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

import pytest
from torch import nn

import tensorquill
from tensorquill.flight import ConnectionClosedAtOnce, _closed_at_once
from _said import nothing_said

BINARY = os.environ.get("TENSORQUILL_SERVER_BIN")  # conftest names the built one, as for every other test
DEADLINE = 20.0

# gRPC's words for a connection a tensorquill-server at its cap closed at once, as pyarrow 26.0.1 gave them on macOS
# (Dec 4, 2026): the stream's put, then a heartbeat; and for a port nothing listens on.
STREAM_AT_CAP = ("Flight returned unavailable error, with message: failed to connect to all addresses; last error: "
                 "UNAVAILABLE: ipv4:127.0.0.1:63934: Socket closed. gRPC client debug context: UNAVAILABLE:failed to "
                 "connect to all addresses; last error: UNAVAILABLE: ipv4:127.0.0.1:63934: Socket closed")
BEAT_AT_CAP = ("Flight returned unavailable error, with message: failed to connect to all addresses; last error: "
               "UNAVAILABLE: ipv4:127.0.0.1:49611: recvmsg:Connection reset by peer")
NOTHING_THERE = ("Flight returned unavailable error, with message: failed to connect to all addresses; last error: "
                 "UNKNOWN: ipv4:127.0.0.1:49751: Failed to connect to remote host: Connection refused")


def test_a_connection_closed_at_once_is_read_from_grpcs_words_and_a_server_down_is_not():
    for text in (STREAM_AT_CAP, BEAT_AT_CAP):
        found = _closed_at_once("grpc://127.0.0.1:1", text)
        assert isinstance(found, ConnectionClosedAtOnce) and isinstance(found, ConnectionError)
        assert "--max-connections" in str(found) and "grpc://127.0.0.1:1" in str(found)
        # The cap first, then the commonest other cause: a forwarder (ssh -L, kubectl port-forward, a load balancer)
        # whose server behind it is down accepts and closes the same way.
        words = str(found)
        assert words.index("--max-connections") < words.index("a proxy or tunnel") < words.index("is down")
        assert "\n" not in words
    # Nothing listening is a server down: the outage's own line, with gRPC's words, as before.
    assert _closed_at_once("grpc://127.0.0.1:1", NOTHING_THERE) is None
    # A stream that was taken and then ended (a reset mid-stream) is no connection closed at once.
    assert _closed_at_once("grpc://127.0.0.1:1", "Flight returned unavailable error: Connection reset by peer") is None
    # Behind another error: the ack reader's or the writer's close's text is read too.
    assert _closed_at_once("grpc://127.0.0.1:1", "ConnectionError: something else", BEAT_AT_CAP) is not None


def test_a_failed_beat_keeps_no_token_its_error_text_holds():
    """A beat's failure is kept as `last_error`; when its text echoes the token, the token is cut out as the sender's
    `_scrub` cuts it."""
    import threading

    from tensorquill.flight import Heartbeat

    beat = Heartbeat.__new__(Heartbeat)  # its failure handling alone: no thread, no connection
    beat._token, beat._location, beat._rank, beat._run_id, beat.interval = "s3cr3t-t0ken", "grpc://127.0.0.1:1", 0, "r", 1.0
    beat._stopped, beat._said_closed, beat.last_error = threading.Event(), False, None
    beat._failed(PermissionError("refused: Authorization: Bearer s3cr3t-t0ken is not the token"))
    assert beat.last_error is not None
    assert "s3cr3t-t0ken" not in str(beat.last_error) and "s3cr3t-t0ken" not in repr(beat.last_error)
    assert "<token>" in str(beat.last_error) and "PermissionError" in str(beat.last_error)
    # Text without the token is kept as it came, the error itself.
    error = TimeoutError("deadline exceeded")
    beat._failed(error)
    assert beat.last_error is error


# --- Against the real server, its one place held ------------------------------------------------------------------


@pytest.fixture
def capped(tmp_path):
    """The server with `--max-connections 1`, and a client holding its one place: `(endpoint, release)`."""
    flight = pytest.importorskip("pyarrow.flight")
    if not BINARY or not Path(BINARY).exists():
        pytest.skip("tensorquill-server is not built")
    env = {k: v for k, v in os.environ.items() if k != "TENSORQUILL_TOKEN"}
    stderr = (tmp_path / "server-stderr.txt").open("w")
    process = subprocess.Popen(
        [BINARY, "--listen", "127.0.0.1:0", "--store", str(tmp_path / "store"), "--catalog", "off",
         "--watchdog-seconds", "0", "--max-connections", "1"],
        stdout=subprocess.PIPE, stderr=stderr, text=True, env=env,
    )
    try:
        line = process.stdout.readline()
        endpoint = f"grpc://127.0.0.1:{int(line.rsplit(':', 1)[1])}"
        holder = flight.FlightClient(endpoint)
        body = b'{"run_id": "holder", "rank": 0, "phase": "train", "interval_seconds": 15}'
        list(holder.do_action(flight.Action("heartbeat", body)))  # its connection now holds the one place
        yield endpoint, holder.close
        holder.close()
    finally:
        process.send_signal(signal.SIGTERM)
        process.wait(20)
        process.stdout.close()
        stderr.close()
    assert "a Flight connection was closed at once" in (tmp_path / "server-stderr.txt").read_text()


def _wait(condition, seconds: float = DEADLINE, kept=lambda: None) -> None:
    """Until `condition()`; a failure names what `kept()` holds (a `last_error`), so gRPC's own words on another
    platform are seen."""
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting; last_error is {kept()!r}"
        time.sleep(0.02)


def _ours(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("tensorquill:")]


def test_a_heartbeat_closed_at_the_cap_is_said_once_kept_as_last_error_and_tried_again(capped, capsys):
    from tensorquill.flight import Heartbeat

    endpoint, release = capped
    with nothing_said():
        beat = Heartbeat(endpoint, "capped-run", 0, token="", interval=0.1)
        try:
            _wait(lambda: isinstance(beat.last_error, ConnectionClosedAtOnce), kept=lambda: beat.last_error)
            time.sleep(1.0)  # about ten beats more, each closed at once
            assert beat.sent == 0
            assert isinstance(beat.last_error, ConnectionClosedAtOnce)
            lines = _ours(capsys.readouterr().err)
            assert len(lines) == 1, lines
            assert lines[0].startswith("tensorquill: the heartbeat of rank 0 of run 'capped-run' is not taken: the "
                                       f"server at {endpoint} closed the connection as soon as it was accepted")
            assert "--max-connections" in lines[0] and lines[0].endswith("said once.")
            release()  # a place is free: the next beat is taken, and its failure is no longer kept
            _wait(lambda: beat.sent > 0, kept=lambda: beat.last_error)
            _wait(lambda: beat.last_error is None, kept=lambda: beat.last_error)
        finally:
            beat.close()
    assert _ours(capsys.readouterr().err) == []  # said once, not again when a beat is taken


def test_a_stream_closed_at_the_cap_is_said_once_as_what_it_is_and_sent_once_a_place_is_free(
        capped, capsys, tmp_path, monkeypatch):
    from tensorquill.flight import FlightSender

    endpoint, release = capped
    monkeypatch.chdir(tmp_path)
    session = tensorquill.init(nn.Linear(2, 1), run_id="capped-run", every=1, auto_step=False)
    for _ in range(3):
        session.step()
    session.close()
    path = next((tmp_path / "tensorquill-out").glob("capped-run.rank0.jsonl"))
    capsys.readouterr()
    with nothing_said():
        sender = FlightSender(path, endpoint, "capped-run", 0, token="", backoff_base=0.05, backoff_cap=0.2,
                              poll_seconds=0.02)
        _wait(lambda: isinstance(sender.last_error, ConnectionClosedAtOnce), kept=lambda: sender.last_error)
        time.sleep(1.0)  # several streams more at the backoff, each closed at once
        assert isinstance(sender.last_error, ConnectionClosedAtOnce)
        lines = _ours(capsys.readouterr().err)
        assert len(lines) == 1, lines
        assert lines[0].startswith(f"tensorquill: streaming to {endpoint} is failing (the server at {endpoint} "
                                   "closed the connection as soon as it was accepted")
        assert "--max-connections" in lines[0] and "failed to connect to all addresses" not in lines[0]
        release()
        assert sender.close(DEADLINE) is True
    assert sender.acked_offset == path.stat().st_size > 0
    assert sender.last_error is None
    assert _ours(capsys.readouterr().err) == []
