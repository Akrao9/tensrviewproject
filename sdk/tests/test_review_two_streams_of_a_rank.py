"""Two streams of one rank open at once against the real server: what each stream's acknowledgements count.

A sender that lets a stream go (its keep-alives unanswered, or a call it parks after CALL_END_SECONDS) opens the next
one while the server is still taking the batches the first had written. The server then takes batches of both
streams of the rank in turn, and each batch of the other stream forgets the verdicts counted so far
(ingest.rs, accept: "proving::forget" when the batch's stream is not buffer.ack's), while the offset it later
acknowledges to a stream covers that stream's earlier batches too. So an acknowledgement covers rows whose counts
were forgotten, and the sender, which compares the rows its acknowledged batches hold with the counts received,
returns False from close() for a send whose every record is stored, and keeps rows above accounted in its offset
file for every later send of the file.

Seen with real senders against the real server (debug build of e810cc36) on an Apple M1 Pro, Dec 5, 2026:
- every default: a live FlightSender of rank 0 (one stream, never reconnected, keep-alive 15 s, flush 10 s) while
  `python -m tensorquill send` sent a copy of the same rank's file: the send said "sent whole", the live close()
  returned False with 62 of 300 records unaccounted (offset file rows 300, accounted 238); all 300 stored once, no
  finding;
- two ranks at 200 records a second to an S3 store (moto behind a proxy delaying each part's PUT by 4 s, --quota-mib
  1, keep-alive 1 s), e810cc36's own sender: each rank reconnected once when its keep-alives went unanswered; rank 0's
  close() False with 100 of 29,990 unaccounted (offset file accounted 29,890), every record stored once;
- the same with 9eeff6af's sender: 50 of 29,994 unaccounted on one rank.
Added by an independent review of e810cc36. Tests only: this test fails on e810cc36 (the stream the sender still
reads is told 50 of the 150 rows its offset covers).
"""

from __future__ import annotations

import json
import threading
import time

import pytest

pytest.importorskip("pyarrow.flight")
import pyarrow as pa  # noqa: E402
import pyarrow.flight as fl  # noqa: E402

from tensorquill import flight  # noqa: E402

from test_flight_e2e import BINARY, Server  # noqa: E402

pytestmark = pytest.mark.skipif(BINARY is None, reason="tensorquill-server is not built")


def _line(step: int) -> bytes:
    return b'{"run_id":"r","rank":0,"attempt":1,"step":%d,"loss":0.5}\n' % step


def _batches(path):
    """The batches the sender would send for the file, 50 records each: (batch, metadata, rows)."""
    source, out, at = flight.source_id_of(path), [], 0
    while at < path.stat().st_size:
        units, end, _ = flight.read_units(path, at, 50, 1 << 30)
        proof = flight.prove_batch(units, "r")
        metadata = {"schema_version": flight.SCHEMA_VERSION, "run_id": "r", "rank": 0, "min_step": min(proof.steps),
                    "max_step": max(proof.steps), "end_byte_offset": end, "start_byte_offset": at,
                    "source_id": source, "skipped": proof.skipped_units}
        out.append((proof.batch, json.dumps(metadata).encode(), end))
        at = end
    return out


class _Stream:
    def __init__(self, endpoint: str) -> None:
        self.client = fl.FlightClient(endpoint)
        descriptor = fl.FlightDescriptor.for_path("runs", "r", "rank=0")
        self.writer, reader = self.client.do_put(descriptor, flight.sent_schema())
        self.answers: list[dict] = []

        def read() -> None:
            try:
                while True:
                    buffer = reader.read()
                    if buffer is None:
                        return
                    self.answers.append(json.loads(buffer.to_pybytes()))
            except Exception:  # noqa: BLE001  the stream's end
                return

        threading.Thread(target=read, daemon=True).start()

    def put(self, batch) -> None:
        self.writer.write_with_metadata(batch[0], pa.py_buffer(batch[1]))
        time.sleep(0.3)  # taken by the server before the next one

    def acked(self) -> int:
        return max([a.get("end_byte_offset", 0) for a in self.answers if "verdicts" in a] or [0])

    def counted(self) -> int:
        return sum(sum((a.get("verdicts") or {}).values()) for a in self.answers)


def _wait(condition, seconds: float = 20.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.05)


def test_each_streams_acknowledgements_count_every_row_its_offset_covers(tmp_path):
    path = tmp_path / "r.rank0.jsonl"
    path.write_bytes(b"".join(_line(step) for step in range(150)))
    batches = _batches(path)
    rows_through = {end: 50 * (index + 1) for index, (_, _, end) in enumerate(batches)}
    server = Server(tmp_path / "store", 0, "--flush-steps", "1000", "--flush-seconds", "4", "--catalog", "off")
    try:
        endpoint = server.endpoint
        first = _Stream(endpoint)  # the stream the sender let go, still being taken by the server
        first.put(batches[0])
        first.put(batches[1])
        second = _Stream(endpoint)  # the sender's next stream, from its confirmed offset (0 here)
        second.put(batches[0])
        second.put(batches[1])
        first.put(batches[2])  # the first stream's last batch, written before it was let go
        _wait(lambda: first.acked() == batches[2][2])
        second.put(batches[2])
        second.writer.done_writing()
        _wait(lambda: second.acked() == batches[2][2])
        first.writer.done_writing()
        time.sleep(0.5)
    finally:
        assert server.terminate() == 0
    # The first stream's answers are not read by a sender that let it go (its stream number fences them), so what it
    # is told is not asserted. Every row the second stream's acknowledged offset covers is counted once in its verdicts.
    told = {"first": (first.acked(), first.counted()), "second": (second.acked(), second.counted())}
    assert told["second"] == (batches[2][2], rows_through[batches[2][2]]), told
