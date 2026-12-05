"""How the sender ends a stream and what it counts before it says a file is whole: the coordinator's decisions of
Dec 5, 2026 after the review of lane P at e6309675.

- A stream is never left waiting on the server to end a call: every path that ends one ends the writer on a
  short-lived daemon thread and waits a bounded time (`flight.CALL_END_SECONDS`) before the next stream; a writer
  the server keeps parked is abandoned with its call. A late answer on an abandoned call changes nothing (the ack
  reader is fenced by its stream's number).
- close() and send_file are True only when the server accounted for every row of the batches it acknowledged: the
  seven counts received add up to the rows, compared at close (counts for replays of rows in the server's buffer come
  with a later answer), and none of the five other kinds is above zero. The totals are kept in the offset file.
- A verdict that comes ahead of the offset covering it is held, and counted only once that offset is acknowledged.
- A resend from byte 0 to another store that drops kept verdicts says so.

Held against stand-in servers in this process; no server binary is needed. Added by lane P of wave 1.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
pa_flight = pytest.importorskip("pyarrow.flight")

from flight_fake_server import ProofServer  # noqa: E402
from tensorquill import flight  # noqa: E402

RUN = "r"


def step(n: int, value: float = 0.5) -> bytes:
    return b'{"run_id":"r","rank":0,"attempt":1,"step":%d,"loss":%r}\n' % (n, value)


def _file(tmp_path: Path, n: int = 4) -> Path:
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(b"".join(step(i) for i in range(n)))
    return path


def _sender(path: Path, endpoint: str, **more) -> flight.FlightSender:
    options = dict(batch_seconds=0.05, poll_seconds=0.02, backoff_base=0.01, backoff_cap=0.05, keepalive_seconds=0)
    options.update(more)
    return flight.FlightSender(path, endpoint, RUN, 0, **options)


class _Serving:
    def __init__(self, server) -> None:
        self.server = server
        self.thread = threading.Thread(target=server.serve, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self.server

    def __exit__(self, *_) -> None:
        self.server.shutdown()
        self.thread.join(10)


def _wait_for(condition, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)
    return True


# --- ending a stream ---------------------------------------------------------------------------------------------


def _ours() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("tensorquill-flight")]


def test_a_close_on_a_call_the_server_holds_returns_in_time_and_leaves_only_parked_daemon_threads(tmp_path):
    before = set(_ours())  # threads of earlier tests' calls are not this test's
    path = _file(tmp_path)
    with _Serving(ProofServer()) as server:
        server.hold_open = True
        sender = _sender(path, server.endpoint)
        assert _wait_for(lambda: sender.acked_offset == path.stat().st_size, 10)
        started = time.monotonic()
        assert sender.close(timeout=6) is True
        took = time.monotonic() - started
        left = [t for t in _ours() if t not in before]
        alive_sender = [t for t in left if t.name == "tensorquill-flight-rank0"]
        assert took < 6 + 0.5 and not alive_sender, (took, [t.name for t in left])
        # The call the server holds keeps its closer (in writer.close()) and its ack reader (in reader.read())
        # until the server ends it: both daemon threads, named for the parked call.
        assert all(t.daemon and t.name in ("tensorquill-flight-closer", "tensorquill-flight-acks") for t in left), [
            (t.name, t.daemon) for t in left]
        server.release.set()
        assert _wait_for(lambda: not [t for t in _ours() if t not in before], 10), [t.name for t in _ours()]


def test_the_server_ending_a_call_with_unavailable_opens_a_new_stream_at_once(tmp_path):
    path = _file(tmp_path)
    with _Serving(ProofServer()) as server:
        server.unavailable = True
        server.hold_open = True
        sender = _sender(path, server.endpoint)
        assert _wait_for(lambda: server.streams >= 2, flight.CALL_END_SECONDS + 4)
        server.unavailable = False
        assert sender.close(timeout=10) is True


class _LateAnswer(pa_flight.FlightServerBase):
    """Call 1 reads the batch and answers nothing until a second call has opened; then it answers there with an ack
    of the batch's end, in the same store, counting five conflicts, and holds the call. Later calls answer as a server of
    the proof does."""

    def __init__(self) -> None:
        super().__init__("grpc://127.0.0.1:0")
        self.calls = 0
        self.release = threading.Event()
        self.late_sent = threading.Event()
        self.lock = threading.Lock()

    @property
    def endpoint(self) -> str:
        return f"grpc://127.0.0.1:{self.port}"

    def shutdown(self):
        self.release.set()
        super().shutdown()

    def do_put(self, context, descriptor, reader, writer):
        with self.lock:
            self.calls += 1
            number = self.calls
        first_end = 0
        while True:
            try:
                chunk = reader.read_chunk()
            except StopIteration:
                break
            metadata = json.loads(chunk.app_metadata.to_pybytes())
            rows = chunk.data.num_rows if chunk.data is not None else 0
            if number == 1:
                if "start_byte_offset" in metadata and rows:
                    first_end = metadata["end_byte_offset"]
                continue
            if "keepalive" in metadata:
                writer.write(pa.py_buffer(json.dumps({"keepalive": metadata["keepalive"], "store_id": "s"}).encode()))
                continue
            counts = dict.fromkeys(ProofServer.KINDS, 0)
            counts["stored"] = rows
            writer.write(pa.py_buffer(json.dumps({"end_byte_offset": metadata["end_byte_offset"], "store_id": "s",
                                                  "verdicts": counts, "ledger": 1}).encode()))
        if number == 1:
            _wait_for(lambda: self.calls >= 2, 20)
            time.sleep(0.3)
            late = dict.fromkeys(ProofServer.KINDS, 0)
            late["conflict"] = 5
            # The same store and the offset the new stream's batch ends at: taken, it would count five conflicts.
            writer.write(pa.py_buffer(json.dumps({"end_byte_offset": first_end, "store_id": "s",
                                                  "verdicts": late}).encode()))
            self.late_sent.set()
        self.release.wait(30)


def test_a_late_answer_on_an_abandoned_call_changes_nothing(tmp_path):
    path = _file(tmp_path)
    with _Serving(_LateAnswer()) as server:
        sender = _sender(path, server.endpoint, keepalive_seconds=1)
        assert _wait_for(lambda: server.calls >= 2, 15)
        assert server.late_sent.wait(10)
        time.sleep(0.5)
        assert sender.close(timeout=10) is True
    assert sender.verdicts["conflict"] == 0 and sender.verdicts_in_file == {}
    assert json.loads(flight.offset_path(path).read_text())["offset"] == path.stat().st_size


# --- every row accounted for ---------------------------------------------------------------------------------------


def test_an_ack_without_verdicts_leaves_its_rows_unaccounted_said_once(tmp_path, capfd):
    path = _file(tmp_path)
    with _Serving(ProofServer(with_verdicts=False)) as server:
        sender = _sender(path, server.endpoint, batch_steps=2)
        assert sender.close(timeout=10) is False
        assert flight.send_file(path, server.endpoint, RUN, 0, timeout=10) is False
    said = [line for line in capfd.readouterr().err.splitlines()
            if "acknowledged 4 records without saying what it did with them" in line]
    assert len(said) == 2, said  # once by each sender


@pytest.mark.parametrize("bad", [True, -1, "4", 2.0, None])
def test_counts_that_cannot_be_read_leave_rows_unaccounted(tmp_path, bad):
    path = _file(tmp_path)
    with _Serving(ProofServer()) as server:
        server.extra_verdicts = lambda metadata, rows: {"stored": bad}
        assert _sender(path, server.endpoint).close(timeout=10) is False


def test_an_unknown_kind_is_read_as_not_proven_and_said_once(tmp_path, capfd):
    path = _file(tmp_path)
    with _Serving(ProofServer()) as server:
        server.extra_verdicts = lambda metadata, rows: {"stored": -1, "mislaid": 1}
        sender = _sender(path, server.endpoint, batch_steps=2)
        assert sender.close(timeout=10) is False
    assert sender.verdicts_in_file == {"mislaid": 2}
    said = [line for line in capfd.readouterr().err.splitlines() if "mislaid" in line]
    assert len(said) == 1, said


def test_replays_counted_on_a_later_answer_are_accounted_at_close(tmp_path):
    path = _file(tmp_path)
    with _Serving(ProofServer()) as server:
        assert _sender(path, server.endpoint, batch_steps=2).close(timeout=10) is True
        flight.offset_path(path).unlink()
        server.defer_replays = True
        sender = _sender(path, server.endpoint, batch_steps=2)
        assert sender.close(timeout=10) is True
    assert sender.verdicts["replayed"] == 4


def test_the_accounting_is_kept_in_the_offset_file_across_senders(tmp_path):
    path = _file(tmp_path)
    with _Serving(ProofServer()) as server:
        server.extra_verdicts = lambda metadata, rows: {"stored": -1}
        assert _sender(path, server.endpoint).close(timeout=10) is False
        saved = json.loads(flight.offset_path(path).read_text())
        assert (saved["rows"], saved["accounted"]) == (4, 3)
        server.extra_verdicts = None
        assert _sender(path, server.endpoint).close(timeout=10) is False  # nothing new: still short by one
    whole = tmp_path / "whole"
    whole.mkdir()
    other = _file(whole)
    with _Serving(ProofServer()) as server:
        assert _sender(other, server.endpoint).close(timeout=10) is True
        assert _sender(other, server.endpoint).close(timeout=10) is True  # whole by its offset, accounted == sent
        assert flight.send_file(other, server.endpoint, RUN, 0, timeout=10) is True


# --- a verdict ahead of its offset, and verdicts dropped by a resend ------------------------------------------------


class _AheadOnce(ProofServer):
    """The first data answer names an offset past the file's end (no batch of the sender's ends there) with the
    batch's verdicts, and ends the call; later answers are a server of the proof's."""

    def __init__(self) -> None:
        super().__init__()
        self.ahead_sent = False

    def do_put(self, context, descriptor, reader, writer):
        if self.ahead_sent:
            return super().do_put(context, descriptor, reader, writer)
        with self.lock:
            self.streams += 1
        while True:
            try:
                chunk = reader.read_chunk()
            except StopIteration:
                return
            metadata = json.loads(chunk.app_metadata.to_pybytes())
            if "start_byte_offset" not in metadata:
                continue
            rows = chunk.data.to_pylist()
            counts = self._judge(rows)
            answer = {"end_byte_offset": metadata["end_byte_offset"] + 1000, "store_id": self.store_id,
                      "verdicts": counts, "ledger": 1}
            writer.write(pa.py_buffer(json.dumps(answer).encode()))
            self.ahead_sent = True
            time.sleep(0.3)
            raise pa_flight.FlightUnavailableError("the stand-in ends the call")


def test_a_verdict_ahead_of_the_offset_covering_it_is_not_counted_twice_by_a_resend(tmp_path):
    path = _file(tmp_path)
    with _Serving(_AheadOnce()) as server:
        sender = _sender(path, server.endpoint)
        assert sender.close(timeout=15) is True
    # The first answer's counts were never covered by an acknowledged offset; the resend's replays are.
    assert (sender.verdicts["stored"], sender.verdicts["replayed"]) == (0, 4)


def test_a_resend_to_another_store_says_which_kept_verdicts_it_drops(tmp_path, capfd):
    path = _file(tmp_path)
    with _Serving(ProofServer(store_id="store-a")) as first:
        first.extra_verdicts = lambda metadata, rows: {"stored": -1, "conflict": 1}
        assert _sender(path, first.endpoint).close(timeout=10) is False
    capfd.readouterr()
    with _Serving(ProofServer(store_id="store-b")) as second:
        sender = _sender(path, second.endpoint)
        assert sender.close(timeout=10) is True
    said = [line for line in capfd.readouterr().err.splitlines() if "1 conflict" in line]
    assert len(said) == 1 and "store" in said[0], said
    assert sender.verdicts_in_file == {}


# --- the cases of the review of e6309675 (Dec 5, 2026), kept here -----------------------------------------------------


class HeldCall(pa_flight.FlightServerBase):
    """Reads every batch and answers per "mode", and after the sender ends its side keeps the call open until
    "release" is set (or 30 s): "silent" answers nothing; "bad_ack" answers a data batch with an answer that has no
    end_byte_offset."""

    def __init__(self, mode: str) -> None:
        super().__init__("grpc://127.0.0.1:0")
        self.mode = mode
        self.calls = 0
        self.release = threading.Event()
        self.lock = threading.Lock()

    @property
    def endpoint(self) -> str:
        return f"grpc://127.0.0.1:{self.port}"

    def do_put(self, context, descriptor, reader, writer):
        with self.lock:
            self.calls += 1
        while True:
            try:
                chunk = reader.read_chunk()
            except StopIteration:
                break
            metadata = json.loads(chunk.app_metadata.to_pybytes())
            if self.mode == "bad_ack" and "start_byte_offset" in metadata:
                writer.write(pa.py_buffer(json.dumps({"no_offset": 1}).encode()))
        self.release.wait(30)


class _Held:
    def __init__(self, server) -> None:
        self.server = server
        self.thread = threading.Thread(target=server.serve, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self.server

    def __exit__(self, *_) -> None:
        self.server.release.set()
        self.server.shutdown()
        self.thread.join(10)


def test_unanswered_keepalives_on_a_call_the_server_holds_open_a_new_stream(tmp_path):
    path = _file(tmp_path)
    with _Held(HeldCall("silent")) as server:
        sender = flight.FlightSender(path, server.endpoint, RUN, 0, batch_seconds=0.05, poll_seconds=0.02,
                                     backoff_base=0.01, backoff_cap=0.05, keepalive_seconds=1)
        try:
            # Two unanswered keep-alives take about 3 s at the 1 s floor; the stream is opened again after them.
            reopened = _wait_for(lambda: server.calls >= 2, 8.0)
            keepalives = sender.keepalives_sent
        finally:
            server.release.set()
            sender.close(timeout=5)
    assert keepalives >= 2
    assert reopened, f"one call in 8 s: the sender waits in writer.close() on the call the server holds ({sender._life})"


def test_an_answer_the_sender_cannot_read_on_a_call_the_server_holds_opens_a_new_stream(tmp_path):
    path = _file(tmp_path)
    with _Held(HeldCall("bad_ack")) as server:
        sender = flight.FlightSender(path, server.endpoint, RUN, 0, batch_seconds=0.05, poll_seconds=0.02,
                                     backoff_base=0.01, backoff_cap=0.05, keepalive_seconds=0)
        try:
            reopened = _wait_for(lambda: server.calls >= 2, 8.0)
        finally:
            server.release.set()
            sender.close(timeout=5)
    assert reopened, f"one call in 8 s: the sender waits in writer.close() after its ack reader failed ({sender._life})"


def test_close_is_false_when_the_verdicts_account_for_fewer_records_than_were_sent(tmp_path):
    path = _file(tmp_path, 4)
    with _Serving(ProofServer()) as server:
        # The server stores the batch, acknowledges its end and counts one record fewer than it holds: it says
        # nothing of one record (as the server under review did of a row dropped for a null step).
        server.extra_verdicts = lambda metadata, rows: {"stored": -1}
        sender = flight.FlightSender(path, server.endpoint, RUN, 0, batch_seconds=0.05, poll_seconds=0.02,
                                     keepalive_seconds=0)
        ok = sender.close(timeout=10)
    rows = sum(len(rows) for metadata, rows in server.batches if "start_byte_offset" in metadata)
    assert rows == 4 and sum(sender.verdicts.values()) == 3
    assert ok is False, "close() is True although the server accounted for 3 of the 4 records sent"
