"""Lane AR-4 of wave AR, the sender's side: what the production `FlightSender` does when the server
ends its stream because a record batch was malformed (AQ5-R1, AQ5-R2).

A record batch the server's Arrow reader refuses (since Dec 6, 2026 with an error, Arrow 60.2.0; before
that a panic a guard caught) ends the
stream with `INVALID_ARGUMENT` and the message `MALFORMED` below (`server/src/ingest.rs`,
`MALFORMED_BATCH`), and nothing on the acknowledgement channel names the bytes. It is not a refusal
for good (RS10): the server cannot read the batch's rows, so it cannot say they are rows it will never
store, and the same records encoded again may well decode (bytes damaged on the way).

The real sender cannot be made to send a malformed batch (pyarrow encodes every batch it writes), so
the refusal is made by a stand-in server in this process, as in `test_rs10_sender.py`: it stores what
it is sent, and ends the stream with the server's status on the batch that holds a chosen step, for as
long as it is told to. The file is written in three parts so that each is one batch: A, B and C.

What these tests hold:
- the sender keeps its last confirmed offset and sends the same bytes again, at its backoff, for as
  long as the server refuses them; nothing past them is sent; the batch is not counted as refused;
- it says once on stderr, on a line of its own and not the generic outage line (lane AR-7, item 6 of
  the author's list), that the server could not decode the batch from that byte, that it is sent
  again at the backoff, that the local file stays complete, and that if it repeats the sender is
  encoding a batch the server cannot read and it should be reported; a different outage later is
  still said once with the generic line;
- once the server takes the bytes (the damage was on the way), the rest follows and the offset moves.

The SDK matches the refusal by its copy of the server's message (`flight.MALFORMED_BATCH`), held here
equal to `MALFORMED_BATCH` in `server/src/ingest.rs`.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

import pyarrow as pa  # noqa: E402
import pyarrow.flight as pa_flight  # noqa: E402

from tensorquill import flight  # noqa: E402
from tensorquill.flight import BatchRefused, FlightSender, OlderServer, offset_path, read_binding  # noqa: E402
from test_flight import append, record, wait_for  # noqa: E402

A, B, C = range(0, 3), range(3, 5), range(5, 8)

# `MALFORMED_BATCH` in `server/src/ingest.rs`, the status message of a stream whose batch Arrow's reader
# panicked on, sent as INVALID_ARGUMENT.
MALFORMED = ("a malformed record batch, which the Arrow IPC reader cannot decode (its header names bytes or a "
             "layout its body does not hold); nothing of it is stored and the stream ends here")


class Malformed(pa_flight.FlightServerBase):
    """Stores each batch and answers it with its end offset, but ends the stream with the server's
    malformed-batch status on the batch that holds step `refuse`, while `refusing` is set."""

    def __init__(self, refuse: int) -> None:
        super().__init__("grpc://127.0.0.1:0")
        self.refuse = refuse
        self.refusing = threading.Event()
        self.refusing.set()
        self.unavailable = False  # end the stream at that batch as a server going away, not as malformed
        self.lock = threading.Lock()
        self.stored: list[int] = []
        self.batches: list[dict] = []
        self.held = 0
        self._thread = threading.Thread(target=self.serve, daemon=True)
        self._thread.start()

    @property
    def endpoint(self) -> str:
        return f"grpc://127.0.0.1:{self.port}"

    def do_put(self, context, descriptor, reader, writer):
        while True:
            try:
                chunk = reader.read_chunk()
            except StopIteration:
                return
            metadata = json.loads(chunk.app_metadata.to_pybytes())
            steps = [row["step"] for row in chunk.data.to_pylist()] if chunk.data is not None else []
            end = metadata["end_byte_offset"]
            if not steps:
                writer.write(pa.py_buffer(json.dumps({"store_id": "store-test", "end_byte_offset": 0}).encode()))
                continue
            with self.lock:
                self.batches.append({"steps": steps, "end": end})
                if self.refuse in steps and self.refusing.is_set():
                    if self.unavailable:
                        raise pa_flight.FlightUnavailableError("the server is going away for a moment")
                    raise pa.ArrowInvalid(MALFORMED)
                self.stored += [s for s in steps if s not in self.stored]
                self.held = end
            # Every row accounted for, as a server of the proof answers (close() is True only then, Dec 5, 2026).
            writer.write(pa.py_buffer(json.dumps({"store_id": "store-test", "end_byte_offset": end, "verdicts": {"stored": len(steps), "replayed": 0, "conflict": 0, "gap": 0, "late": 0, "unproven": 0, "dropped": 0}}).encode()))

    def seen(self, steps: range) -> int:
        """How many batches arrived that begin at the first of `steps`."""
        with self.lock:
            return sum(1 for batch in self.batches if batch["steps"][0] == steps[0])

    def stop(self) -> None:
        self.shutdown()
        self._thread.join(10)


@pytest.fixture
def server():
    one = Malformed(B[0])
    one.senders = []  # closed before the server stops, so a test that fails part way does not hang it
    yield one
    one.refusing.clear()
    one.unavailable = False
    for sender in one.senders:
        sender.close(timeout=2.0)
    one.stop()


def test_a_batch_refused_as_malformed_is_sent_again_from_the_last_confirmed_offset(tmp_path: Path, server, capfd):
    path = tmp_path / "run-a.rank0.jsonl"
    sender = FlightSender(path, server.endpoint, "run-a", 0, batch_seconds=0.05, poll_seconds=0.02, backoff_cap=0.2)
    server.senders.append(sender)
    append(path, [record(step) for step in A])
    wait_for(lambda: server.held == path.stat().st_size)
    after_a = path.stat().st_size
    wait_for(lambda: (read_binding(offset_path(path)) or {}).get("offset") == after_a)
    append(path, [record(step) for step in B])
    wait_for(lambda: server.seen(B) >= 1)
    append(path, [record(step) for step in C])
    after_c = path.stat().st_size

    # While the server refuses B, the same bytes go again at the backoff, and nothing past them.
    wait_for(lambda: server.seen(B) >= 3)
    assert read_binding(offset_path(path))["offset"] == after_a
    assert server.stored == list(A) and server.seen(C) == 0
    assert sender.refused_batches == 0 and sender.last_refused is None
    error = sender.last_error
    assert not isinstance(error, (BatchRefused, OlderServer)), repr(error)
    assert isinstance(error, flight.MalformedBatch), repr(error)
    assert "a malformed record batch" in str(error), repr(error)
    said = capfd.readouterr().err
    assert said.count("streaming to") == 0, said  # not the generic outage line
    # The one line about the batch (a line before it says the file did not exist yet when the sender started).
    (said,) = [line for line in said.splitlines() if "could not decode" in line]
    assert said.startswith(f"tensorquill: the server at {server.endpoint} could not decode the record batch this "
                           f"sender sent from byte {after_a} of {path}: {MALFORMED}. "), said
    assert (f"It is sent again from byte {after_a} at the backoff, and {path} stays complete. If this repeats, "
            "this tensorquill is encoding a record batch the server cannot read: please report it. Training "
            "continues; said once.") in said, said
    wait_for(lambda: server.seen(B) >= 5)
    assert capfd.readouterr().err == ""  # said once

    # The damage was on the way: the server takes B now, and C follows.
    server.refusing.clear()
    wait_for(lambda: server.held == after_c, timeout=5.0)
    assert sender.close(timeout=5.0) is True
    assert server.stored == [*A, *B, *C]
    assert read_binding(offset_path(path))["offset"] == after_c
    assert sender.refused_batches == 0


def test_a_different_outage_after_the_malformed_line_still_gets_the_generic_line_once(tmp_path: Path, server, capfd):
    path = tmp_path / "run-a.rank0.jsonl"
    sender = FlightSender(path, server.endpoint, "run-a", 0, batch_seconds=0.05, poll_seconds=0.02, backoff_cap=0.2)
    server.senders.append(sender)
    append(path, [record(step) for step in A])
    wait_for(lambda: (read_binding(offset_path(path)) or {}).get("offset") == path.stat().st_size)
    append(path, [record(step) for step in B])
    wait_for(lambda: server.seen(B) >= 3)
    first = capfd.readouterr().err
    assert first.count("could not decode the record batch") == 1 and "streaming to" not in first, first
    server.unavailable = True
    seen = server.seen(B)
    wait_for(lambda: server.seen(B) >= seen + 3)
    second = capfd.readouterr().err
    assert second.count("streaming to") == 1 and "is failing" in second, second
    assert "could not decode" not in second, second
    server.unavailable = False
    seen = server.seen(B)
    wait_for(lambda: server.seen(B) >= seen + 3)
    assert capfd.readouterr().err == ""  # neither line again: each is said once
    assert isinstance(sender.last_error, flight.MalformedBatch)
    server.refusing.clear()
    assert sender.close(timeout=5.0) is True
    assert server.stored == [*A, *B]


def test_last_error_is_set_once_already_read_never_the_raw_error_first(tmp_path: Path, server, monkeypatch):
    """The sender works out what a failure is (here a malformed batch) before it sets `last_error`, so a reader never
    sees the raw ArrowInvalid in between. Until Dec 4, 2026 it set the raw error first and replaced it, and a test that
    read `last_error` in that moment failed about 1 time in 10; with a 0.3 s pause in the reading, every time."""
    real = FlightSender._failed_stream

    def slow(self, error, *, include_closed=True):
        time.sleep(0.3)
        return real(self, error, include_closed=include_closed)

    monkeypatch.setattr(FlightSender, "_failed_stream", slow)
    path = tmp_path / "run-a.rank0.jsonl"
    sender = FlightSender(path, server.endpoint, "run-a", 0, batch_seconds=0.05, poll_seconds=0.02, backoff_cap=0.2)
    server.senders.append(sender)
    append(path, [record(step) for step in A])
    wait_for(lambda: (read_binding(offset_path(path)) or {}).get("offset") == path.stat().st_size)
    append(path, [record(step) for step in B])
    seen: set[str] = set()
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        seen.add(type(sender.last_error).__name__)
        time.sleep(0.005)
    assert server.seen(B) >= 2
    assert seen <= {"NoneType", "MalformedBatch"} and "MalformedBatch" in seen, seen
    server.refusing.clear()
    assert sender.close(timeout=5.0) is True

def test_the_sdks_copy_of_the_servers_malformed_batch_message_is_the_servers():
    source = (Path(__file__).resolve().parents[2] / "server" / "src" / "ingest.rs").read_text(encoding="utf-8")
    # One way to match each character: with re.S a backslash and the character after it, a line end too, is one case.
    (literal,) = re.findall(r'^const MALFORMED_BATCH: &str = "((?:[^"\\]|\\.)*)";$', source, re.M | re.S)
    text = re.sub(r"\\\n\s*", "", literal)  # a Rust string's line continuations
    assert text == flight.MALFORMED_BATCH == MALFORMED
