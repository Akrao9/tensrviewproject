"""Faults found by an independent review of lane P of wave 1 (the sender's side of the upload proof) at e6309675, each
test failing there.

1. A keep-alive that goes unanswered on a call the server keeps open (it reads the batches and answers nothing, and
   does not end the call when the sender ends its side) never leads to a new stream: the sender says the stream "is
   opened again" and then waits in "writer.close()" for as long as the server holds the call, so nothing more of the
   file is sent for the rest of the job. Measured on an Apple M1 Pro, Dec 5, 2026, pyarrow 26.0.1: one call in 65 s,
   the sender thread in "writer.close()" throughout. Calling "done_writing()" first does not help; dropping the
   close only moves the wait to where the writer is freed.
2. The same wait on the path where the ack reader failed on an answer it cannot read (here an answer without
   "end_byte_offset"): "writer.close()" waits for the server's end, and no new stream is opened. This one is the
   base's too (c21791c0 waits at the same line); it is held here because the lane's own fix covers one path only.
3. A server that acknowledges every byte but accounts for fewer records than were sent (stored plus replayed plus
   the five other kinds short of the rows) is taken at its offset: close() returns True although a record is
   neither stored nor replayed by the server's own count.
4. "end_unknown=True" without "sends_end=True" declares nothing: no "end_version" on any batch, so the server reads
   the stream as one from a sender that never declared the end message (finished), the opposite of what
   "end_unknown" is for.

Tests only; no server binary is needed.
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


def step(n: int) -> bytes:
    return b'{"run_id":"r","rank":0,"attempt":1,"step":%d,"loss":0.5}\n' % n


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


def _wait_for(condition, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)
    return True


def _file(tmp_path: Path, n: int = 3) -> Path:
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(b"".join(step(i) for i in range(n)))
    return path


def test_unanswered_keepalives_on_a_call_the_server_holds_open_a_new_stream(tmp_path):
    path = _file(tmp_path)
    with _Held(HeldCall("silent")) as server:
        sender = flight.FlightSender(path, server.endpoint, RUN, 0, batch_seconds=0.05, poll_seconds=0.02,
                                     backoff_base=0.01, backoff_cap=0.05, keepalive_seconds=0.2)
        try:
            # Two unanswered keep-alives take about 0.6 s; the stream is said to be opened again after them.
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


def test_end_unknown_alone_declares_the_end_message(tmp_path):
    path = _file(tmp_path, 1)
    with _Serving(ProofServer()) as server:
        sender = flight.FlightSender(path, server.endpoint, RUN, 0, batch_seconds=0.05, poll_seconds=0.02,
                                     keepalive_seconds=0, end_unknown=True)
        assert sender.close(timeout=10) is True
    data = [metadata for metadata, _ in server.batches if "start_byte_offset" in metadata]
    assert data and not any("rank_end" in metadata for metadata, _ in server.batches)
    assert all(metadata.get("end_version") == 1 for metadata in data), data
