"""The sender (`flight.py`, lane AD4): a record field the typed Arrow schema cannot encode (item 4),
what the sender keeps when a stream ends without it having closed it (item 5), and whether the
refusal's answer is read before the status that ends the stream (item 6, RS10).
"""

from __future__ import annotations

import sys
import threading
import types
from pathlib import Path

import pytest


# --- Items 4 and 5: an in-process stand-in for the server, whose ending a test chooses -------

def _flight():
    return pytest.importorskip("pyarrow.flight")


def _record(step, **more):
    return {"schema_version": 1, "run_id": "run-a", "rank": 0, "attempt": 1, "step": step, "ts": 1.0 + step,
            "grad_norm": 0.5, "lr": [0.01], **more}


def _append(path: Path, records) -> None:
    import json

    with path.open("a", encoding="utf-8") as file:
        for item in records:
            file.write(json.dumps(item, separators=(",", ":")) + "\n")


def _wait(condition, timeout: float = 15.0) -> None:
    import time

    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting")
        time.sleep(0.02)


@pytest.fixture
def stand_in():
    import json

    flight = _flight()
    pa = pytest.importorskip("pyarrow")

    class StandIn(flight.FlightServerBase):
        """Keeps every row and acks every batch, except that with `ending` set it ends one stream, once,
        at the second batch of rows it has been sent: "unavailable" raises UNAVAILABLE, "return" ends
        the stream with OK. Later streams are taken whole, so a sender's retry does not end again."""

        def __init__(self) -> None:
            super().__init__("grpc://127.0.0.1:0")
            self.rows: list[dict] = []
            self.ending: str | None = None
            self.batches = 0
            self.ended = 0

        def do_put(self, context, descriptor, reader, writer):
            while True:
                try:
                    chunk = reader.read_chunk()
                except StopIteration:
                    return
                metadata = json.loads(chunk.app_metadata.to_pybytes())
                if chunk.data is not None and chunk.data.num_rows:
                    self.batches += 1
                    if self.ending and self.batches == 2:
                        self.ended += 1
                        if self.ending == "unavailable":
                            raise flight.FlightUnavailableError("going away")
                        return
                    self.rows.extend(chunk.data.to_pylist())
                rows = chunk.data.num_rows if chunk.data is not None else 0
                # Every row accounted for, as a server of the proof answers (close() is True only then, Dec 5, 2026).
                writer.write(pa.py_buffer(json.dumps({"store_id": "store-test", "end_byte_offset": metadata["end_byte_offset"],
                                                      "verdicts": {"stored": rows, "replayed": 0, "conflict": 0, "gap": 0, "late": 0, "unproven": 0, "dropped": 0}}).encode()))

    server = StandIn()
    thread = threading.Thread(target=server.serve, daemon=True)
    thread.start()
    server.endpoint = f"grpc://127.0.0.1:{server.port}"
    yield server
    server.shutdown()


def _sender(path, endpoint, **options):
    from tensorquill.flight import FlightSender

    options = {"batch_seconds": 0.02, "poll_seconds": 0.02, "backoff_base": 0.02, "backoff_cap": 0.1, **options}
    return FlightSender(path, endpoint, "run-a", 0, **options)


# --- Item 4: a field the typed Arrow schema cannot encode ------------------------------------

_UNENCODABLE = {
    "an integer too large for a float": {"grad_norm": 10**400},
    "a logged scalar too large for a float": {"scalars": {"loss": 10**400, "acc": 0.5}},
    "a top-k past int32": {"moe_top_k": {"router": 2**40}},
    "an expert count past int64": {"moe": {"router": [1, 2**70]}},
    "a parameter name with a lone surrogate": {"grad_norms": {"w\ud800": 1.0, "b": 2.0}},
    "a frozen name with a lone surrogate": {"weights_unchanged": ["w\ud800"]},
    "a data wait too large for a float": {"data_wait": 10**400},
}


@pytest.mark.parametrize("fields", list(_UNENCODABLE.values()), ids=list(_UNENCODABLE))
def test_unencodable_field_the_step_is_sent_with_that_field_in_extra_json(fields):
    """Before, `rows_to_send` left the whole step out (counted as skipped) for each of these; the
    stream went on. Now the rest of the row is sent, the value travels in `extra_json`, and reads
    back as written."""
    pytest.importorskip("pyarrow")
    from tensorquill.flight import flight_schema, row_to_record, rows_to_send

    bad, good = _record(5, **fields), _record(6)
    moved: list = []
    batch, steps, skipped = rows_to_send([bad, good], flight_schema(), moved)
    assert steps == [5, 6] and skipped == 0
    assert moved == [(5, key) for key in fields]
    back = {row["step"]: row_to_record(row) for row in batch.to_pylist()}
    for key, value in fields.items():
        assert back[5][key] == value
    assert back[5]["ts"] == 6.0 and back[5]["lr"] == [0.01] and back[6] == row_to_record(
        rows_to_send([good], flight_schema())[0].to_pylist()[0])


def test_unencodable_key_column_still_skips_the_line():
    """A key column cannot travel in `extra_json`: such a line is skipped and counted, as before."""
    pytest.importorskip("pyarrow")
    from tensorquill.flight import flight_schema, rows_to_send

    moved: list = []
    batch, steps, skipped = rows_to_send([_record(5, rank=2**40), _record(6), _record(7, grad_norm=10**400)],
                                         flight_schema(), moved)
    assert steps == [6, 7] and skipped == 1 and moved == [(7, "grad_norm")]


def test_unencodable_field_through_the_sender_every_step_reaches_the_server_and_it_is_said_once(
        tmp_path, stand_in, capsys):
    path = tmp_path / "run-a.rank0.jsonl"
    _append(path, [_record(0), _record(1, grad_norm=10**400), _record(2, moe_top_k={"r": 2**40}), _record(3)])
    sender = _sender(path, stand_in.endpoint)
    assert sender.close(timeout=20) is True
    assert sorted(row["step"] for row in stand_in.rows) == [0, 1, 2, 3]  # before: 0 and 3
    assert sender.moved_fields == 2 and sender.skipped_lines == 0
    said = [line for line in capsys.readouterr().err.splitlines() if "extra_json" in line]
    assert len(said) == 1 and "step 1's 'grad_norm'" in said[0]


# --- Item 5: what the sender keeps when a stream ends without it having closed it ------------

def test_stream_end_a_server_that_ends_the_stream_with_unavailable_is_explained(tmp_path, stand_in):
    import json

    stand_in.ending = "unavailable"
    path = tmp_path / "run-a.rank0.jsonl"
    _append(path, [_record(0)])
    sender = _sender(path, stand_in.endpoint, token="SECRET-TOKEN-123", batch_steps=1)
    try:
        _wait(lambda: sender.acked_offset > 0)
        first_ack = sender.acked_offset
        _append(path, [_record(1), _record(2)])
        _wait(lambda: sender.last_stream_end is not None)
        end = dict(sender.last_stream_end)
        assert end["grpc_status"] == "UNAVAILABLE" and end["grpc_code"] == 14
        assert "going away" in end["details"] and end["error"] == "FlightUnavailableError"
        assert end["stream_opened"] and end["seconds_open"] >= 0
        assert end["batches_sent"] >= 1 and end["bytes_sent"] >= first_ack and end["arrow_bytes_sent"] > 0
        assert end["acks"] >= 1 and end["last_acked_offset"] == first_ack and end["start_offset"] == 0
        assert end["sender_closing"] is False
        assert end["ack_reader_error"] is None or isinstance(end["ack_reader_error"], str)
        assert end["writer_close_error"] is None or isinstance(end["writer_close_error"], str)
        assert "SECRET" not in json.dumps(end) and "authorization" not in json.dumps(end).lower()
        # The next stream takes the rest: progress clears `last_error`, and the explanation stays.
        _wait(lambda: sender.acked_offset == path.stat().st_size)
        _wait(lambda: sender.last_error is None)
        assert sender.last_stream_end == end and stand_in.ended == 1
    finally:
        assert sender.close(timeout=20) is True


def test_stream_end_keeps_no_frame_of_the_stream_alive(tmp_path, stand_in):
    """What is kept of a stream's ending is text: an error kept whole holds its traceback, and through
    it the stream's frames and its gRPC objects, the cycle `_without_traceback` is there to avoid."""
    import gc

    stand_in.ending = "unavailable"
    path = tmp_path / "run-a.rank0.jsonl"
    _append(path, [_record(0)])
    gc.collect()
    gc.disable()  # so a cycle the failed stream leaves is still there to be found
    try:
        sender = _sender(path, stand_in.endpoint, batch_steps=1)
        try:
            _wait(lambda: sender.acked_offset > 0)
            _append(path, [_record(1)])
            _wait(lambda: sender.last_stream_end is not None)
            _wait(lambda: sender.acked_offset == path.stat().st_size)
            assert all(isinstance(v, (str, int, float, bool, type(None))) for v in sender.last_stream_end.values())
            gc.set_debug(gc.DEBUG_SAVEALL)
            try:
                gc.collect()
                kept = [o for o in gc.garbage if isinstance(o, types.FrameType) and o.f_code.co_name == "_stream"]
            finally:
                gc.set_debug(0)
                gc.garbage.clear()
            assert kept == []
        finally:
            assert sender.close(timeout=20) is True
    finally:
        gc.enable()


def test_stream_end_a_server_that_ends_the_stream_with_ok_is_kept_too(tmp_path, stand_in):
    stand_in.ending = "return"
    path = tmp_path / "run-a.rank0.jsonl"
    _append(path, [_record(0)])
    sender = _sender(path, stand_in.endpoint, batch_steps=1)
    try:
        _wait(lambda: sender.acked_offset > 0)
        _append(path, [_record(1)])
        _wait(lambda: sender.last_stream_end is not None)
        end = sender.last_stream_end
        assert end["grpc_status"] is None and end["grpc_code"] is None and end["error"] == "ConnectionError"
        assert "ended the stream" in end["details"] and end["batches_sent"] >= 2
    finally:
        assert sender.close(timeout=20) is True


def test_stream_end_a_stream_the_sender_closed_keeps_nothing(tmp_path, stand_in):
    path = tmp_path / "run-a.rank0.jsonl"
    _append(path, [_record(step) for step in range(5)])
    sender = _sender(path, stand_in.endpoint)
    assert sender.close(timeout=20) is True
    assert sender.last_stream_end is None and sender.last_error is None


# --- Item 6 (RS10): is the refusal's answer read before the status that ends the stream? -----

def test_rs10_the_answer_is_read_before_the_status_every_time_with_pyarrows_server(tmp_path):
    """The rule needs the sender's ack reader to take the server's last message (the refused range)
    before the error status ends the call. With pyarrow's own server (the stand-in of
    `test_rs10_sender.py`), 20 runs: each time the refusal is counted once, B is not sent again and
    the saved offset reaches the end of C. Not shown for the real server, which is checked on the trial
    tree. A stream that fails waits for its ack reader (`ACK_DRAIN_SECONDS`) before the next one
    chooses where to start, so an answer that came before the status is never left unread."""
    pytest.importorskip("pyarrow")
    sys.path.insert(0, str(Path(__file__).parent))
    import test_rs10_sender as rs10

    from tensorquill.flight import offset_path, read_binding

    for attempt in range(20):
        one = rs10.Refusing(rs10.B[0], "exact")
        try:
            run = rs10.the_run(tmp_path / f"run{attempt}", one) if (tmp_path / f"run{attempt}").mkdir() is None else None
            rs10.wait_for(lambda: one.held == run["after_c"], timeout=10.0)
            assert run["sender"].close(timeout=5.0) is False  # a batch refused for good: not all stored
            assert run["sender"].refused_batches == 1 and one.seen(rs10.B) == 1, attempt
            assert read_binding(offset_path(run["path"]))["offset"] == run["after_c"], attempt
            assert run["sender"].last_refused == {"start_byte_offset": run["after_a"],
                                                  "end_byte_offset": run["after_b"], "column": "step"}
        finally:
            one.stop()
