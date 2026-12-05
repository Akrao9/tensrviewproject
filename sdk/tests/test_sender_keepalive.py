"""The sender's keep-alive (the wave-1 contract of Dec 4, 2026, point 9). Behind nginx a quiet stream was cut by the
proxy's idle timers although gRPC PINGs it every 30 s; only a frame the server answers keeps it. After
`keepalive_seconds` without a write on the stream the sender writes an empty batch whose metadata is the store
question's with `"keepalive": k`; any answer after it counts as alive, and two in a row with none end the stream,
which the sender opens again through its usual path. Held against `flight_fake_server.ProofServer` with short
intervals (1 s, the floor); the tests that expect none use an interval far above how long they watch. Added by lane P of wave 1.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("pyarrow.flight")

from flight_fake_server import ProofServer  # noqa: E402
from tensorquill import flight  # noqa: E402

RUN = "r"


def step(n: int) -> bytes:
    return b'{"run_id":"r","rank":0,"attempt":1,"step":%d,"loss":0.5}\n' % n


def _sender(path: Path, endpoint: str, **more) -> flight.FlightSender:
    options = dict(batch_seconds=0.05, poll_seconds=0.02, backoff_base=0.01, backoff_cap=0.05)
    options.update(more)
    return flight.FlightSender(path, endpoint, RUN, 0, **options)


class _Serving:
    def __init__(self, server: ProofServer) -> None:
        self.server = server
        self.thread = threading.Thread(target=server.serve, daemon=True)

    def __enter__(self) -> ProofServer:
        self.thread.start()
        return self.server

    def __exit__(self, *_) -> None:
        self.server.shutdown()
        self.thread.join(10)


def _wait(condition, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def _file(tmp_path: Path, steps=range(2)) -> Path:
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(b"".join(step(n) for n in steps))
    return path


@pytest.mark.parametrize("answer", ["new", "old"])
def test_a_quiet_stream_sends_keepalives_and_an_answer_keeps_it(tmp_path, answer):
    """A new server's answer names the keep-alive (`{"keepalive": k, "store_id"}`, no offset, as the server of the
    proof was built); an old server answers it as the store question. Either keeps the
    stream: it stays the one stream, and the offset stays where the data's ack put it."""
    path = _file(tmp_path)
    with _Serving(ProofServer(answer_keepalive=answer)) as server:
        sender = _sender(path, server.endpoint, keepalive_seconds=1)
        _wait(lambda: sender.acked_offset == path.stat().st_size)
        _wait(lambda: len(server.keepalives) >= 4)
        assert sender.close(timeout=10) is True
    assert server.streams == 1 and server.problems == []
    sent = server.keepalives[:4]
    assert [m["keepalive"] for m in sent] == [1, 2, 3, 4]
    for metadata in sent:
        # The store question's keys, with the start every empty batch names since the server's second round (Dec 5,
        # 2026: an empty batch that names none is refused as its stream's first) and the file it belongs to.
        assert {k: v for k, v in metadata.items() if k != "keepalive"} == {
            "schema_version": 3, "run_id": RUN, "rank": 0, "min_step": None, "max_step": None, "end_byte_offset": 0,
            "start_byte_offset": 0, "source_id": flight.source_id_of(path), "skipped": []}
    assert json.loads(flight.offset_path(path).read_text())["offset"] == path.stat().st_size
    assert sender.keepalives_sent >= 4


def test_two_keepalives_with_no_answer_open_the_stream_again(tmp_path, capfd):
    path = _file(tmp_path)
    with _Serving(ProofServer(answer_keepalive="none")) as server:
        sender = _sender(path, server.endpoint, keepalive_seconds=1)
        _wait(lambda: sender.acked_offset == path.stat().st_size)
        _wait(lambda: server.streams >= 2)
        # The offset file, not acked_offset: a new stream reads 0 there until the server has named its store.
        acked = json.loads(flight.offset_path(path).read_text())["offset"]
        _wait(lambda: 2 in server.keepalive_streams)
        assert sender.close(timeout=10) is True
    first = [k for k, s in zip(server.keepalives, server.keepalive_streams) if s == 1]
    assert [m["keepalive"] for m in first] == [1, 2]  # two unanswered, then the stream was let go
    assert acked == path.stat().st_size  # the reconnect moved nothing back
    assert server.questions >= 1  # the second stream asked for the store, with its saved offset
    assert "keep-alive" in capfd.readouterr().err


def test_a_busy_stream_sends_no_keepalive(tmp_path):
    path = _file(tmp_path, range(1))
    with _Serving(ProofServer()) as server:
        sender = _sender(path, server.endpoint, keepalive_seconds=1.5)
        for n in range(1, 50):
            with path.open("ab") as file:
                file.write(step(n))
            time.sleep(0.05)
        assert sender.close(timeout=10) is True
    assert server.keepalives == [] and len(server.batches) > 5


def test_an_interval_of_0_sends_none(tmp_path):
    path = _file(tmp_path)
    with _Serving(ProofServer()) as server:
        sender = _sender(path, server.endpoint, keepalive_seconds=0)
        _wait(lambda: sender.acked_offset == path.stat().st_size)
        time.sleep(1.0)
        assert sender.close(timeout=10) is True
    assert server.keepalives == []


def test_the_interval_comes_from_the_environment_and_a_bad_value_is_said_and_passed_over(tmp_path, monkeypatch):
    monkeypatch.setenv(flight.KEEPALIVE_ENV, "1")
    path = _file(tmp_path)
    with _Serving(ProofServer()) as server:
        sender = _sender(path, server.endpoint)
        _wait(lambda: len(server.keepalives) >= 1)
        assert sender.close(timeout=10) is True
    for bad in ("soon", "-1", "nan", "inf"):
        monkeypatch.setenv(flight.KEEPALIVE_ENV, bad)
        with pytest.warns(RuntimeWarning, match=flight.KEEPALIVE_ENV):
            assert flight.keepalive_seconds_from_env() == flight.KEEPALIVE_SECONDS
    monkeypatch.setenv(flight.KEEPALIVE_ENV, "0")
    assert flight.keepalive_seconds_from_env() == 0.0
    monkeypatch.delenv(flight.KEEPALIVE_ENV)
    assert flight.keepalive_seconds_from_env() == flight.KEEPALIVE_SECONDS == 15.0


def test_the_store_question_comes_first_and_keepalives_do_not_move_a_resumed_offset(tmp_path):
    path = _file(tmp_path)
    with _Serving(ProofServer()) as server:
        assert _sender(path, server.endpoint, keepalive_seconds=0).close(timeout=10) is True
        saved = json.loads(flight.offset_path(path).read_text())
        sender = _sender(path, server.endpoint, keepalive_seconds=1)
        _wait(lambda: len(server.keepalives) >= 2)
        assert sender.acked_offset == saved["offset"]
        assert sender.close(timeout=10) is True
    assert server.questions == 1
    assert json.loads(flight.offset_path(path).read_text()) == saved


def test_a_positive_interval_below_1_s_is_raised_to_1_s_and_said(tmp_path, monkeypatch):
    path = _file(tmp_path)
    with pytest.warns(RuntimeWarning, match="1 s"):
        sender = _sender(path, "grpc://127.0.0.1:9", keepalive_seconds=0.2)
    assert sender._keepalive == flight.KEEPALIVE_FLOOR == 1.0
    sender.close(timeout=0.2)
    monkeypatch.setenv(flight.KEEPALIVE_ENV, "0.5")
    with pytest.warns(RuntimeWarning, match="1 s"):
        assert flight.keepalive_seconds_from_env() == 1.0


def test_a_dead_stream_is_let_go_three_intervals_after_the_last_write(tmp_path):
    """Two keep-alives unanswered: the first goes one interval after the last write, the second one interval later,
    and one interval after that the stream is let go; the next opens once the old writer is ended or parked."""
    path = _file(tmp_path)
    with _Serving(ProofServer(answer_keepalive="none")) as server:
        server.hold_open = True
        sender = _sender(path, server.endpoint, keepalive_seconds=1)
        _wait(lambda: sender.acked_offset == path.stat().st_size)
        acked = time.monotonic()
        _wait(lambda: server.streams >= 2)
        took = time.monotonic() - acked
        assert sender.close(timeout=10) is True
    assert 2.5 <= took <= 3 + flight.CALL_END_SECONDS + 1.0, took


def test_a_late_answer_inside_the_keepalive_window_keeps_the_stream(tmp_path):
    """The data's answer comes 1.5 s late at an interval of 1 s: after the first keep-alive and before the second is
    judged, so it counts as alive and the stream stays the one stream."""
    path = _file(tmp_path)
    with _Serving(ProofServer()) as server:
        server.delay = 1.5
        sender = _sender(path, server.endpoint, keepalive_seconds=1)
        _wait(lambda: sender.acked_offset == path.stat().st_size)
        time.sleep(2.5)
        assert sender.close(timeout=10) is True
    assert server.streams == 1 and sender.keepalives_sent >= 1


def test_an_answer_later_than_the_keepalive_window_ends_the_stream_once(tmp_path):
    """The first answer comes 3.5 s late at an interval of 1 s: two keep-alives go unanswered first, so the stream is
    let go once; the next stream, answered at once, sends the file again and the late answer changes nothing."""
    path = _file(tmp_path)
    with _Serving(ProofServer()) as server:
        server.delay = 3.5
        sender = _sender(path, server.endpoint, keepalive_seconds=1)
        _wait(lambda: server.streams >= 2)
        server.delay = 0.0
        _wait(lambda: sender.acked_offset == path.stat().st_size)
        assert sender.close(timeout=10) is True
    assert server.streams == 2 and server.problems == []
