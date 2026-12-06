"""RS10, the sender's side (`DETECTOR_RULES_CONTRACT.md`, part 8): the production `FlightSender`'s
saved offset when the server refuses a batch for good.

The real server cannot be made to refuse a batch of the real sender, which builds every batch from
one schema. So the refusal is injected by a stand-in server in this process: it stores what it is
sent, and refuses the batch that holds a chosen step, with or without the answer the contract
states. The file is written in three parts so that each is one batch: A, B and C.

The rule under test: the sender moves its saved offset for two reasons only. The server confirmed
it stored the bytes, or the server confirmed, naming exactly the byte range the sender sent, that it
refused them for good. A refusal with no answer, or with an answer that names another range, moves
nothing: the sender keeps its last confirmed offset.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

import pyarrow as pa  # noqa: E402
import pyarrow.flight as pa_flight  # noqa: E402

from tensorquill.flight import FlightSender, offset_path, read_binding  # noqa: E402
from test_flight import append, record, wait_for  # noqa: E402

A, B, C = range(0, 3), range(3, 5), range(5, 8)
REFUSED = "column `step` is Utf8, not Int64; the batch is refused"


class Refusing(pa_flight.FlightServerBase):
    """Stores each batch and answers it with its end offset, but refuses the batch that holds
    step `refuse`. `answer` says what it tells the sender first: `"exact"` names the byte range it
    was sent; `"other"` names another range, `"start"` a range whose start alone is wrong, `"end"` one
    whose end alone is wrong; and `None` says nothing before the status."""

    def __init__(self, refuse: int, answer: str | None) -> None:
        super().__init__("grpc://127.0.0.1:0")
        self.refuse, self.answer = refuse, answer
        self.store_id = f"store-{id(self):x}"  # each stand-in a store of its own
        self.lock = threading.Lock()
        self.stored: list[int] = []
        self.batches: list[dict] = []   # every batch with rows that arrived: its steps and byte range
        self.held = 0                   # the end of the last bytes stored
        # Where the sender's next stream begins, as far as this server has settled its bytes: `held`,
        # or the end of a range it refused and named exactly (lane AD4: a new stream's first batch was
        # taken to begin at `held`, which after a confirmed refusal is the start of the refused bytes).
        self.settled = 0
        self._thread = threading.Thread(target=self.serve, daemon=True)
        self._thread.start()

    @property
    def endpoint(self) -> str:
        return f"grpc://127.0.0.1:{self.port}"

    def do_put(self, context, descriptor, reader, writer):
        start = None
        while True:
            try:
                chunk = reader.read_chunk()
            except StopIteration:
                return
            metadata = json.loads(chunk.app_metadata.to_pybytes())
            steps = [row["step"] for row in chunk.data.to_pylist()] if chunk.data is not None else []
            end = metadata["end_byte_offset"]
            if not steps:
                writer.write(pa.py_buffer(json.dumps({"store_id": self.store_id, "end_byte_offset": 0}).encode()))
                continue
            with self.lock:
                begin = self.settled if start is None else start
                self.batches.append({"steps": steps, "start": begin, "end": end})
                if self.refuse in steps:
                    if self.answer is not None:
                        named = {"exact": (begin, end), "other": (begin + 1, end + 1),
                                 "start": (begin + 1, end), "end": (begin, end + 1)}[self.answer]
                        writer.write(pa.py_buffer(json.dumps({"store_id": self.store_id, "end_byte_offset": self.held, "refused": {
                            "start_byte_offset": named[0], "end_byte_offset": named[1], "column": "step"}}).encode()))
                        if self.answer == "exact":
                            self.settled = end
                    raise pa.ArrowInvalid(REFUSED)
                self.stored += [s for s in steps if s not in self.stored]
                self.held = self.settled = start = end
            # Every row accounted for, as a server of the proof answers (close() is True only then, Dec 5, 2026).
            writer.write(pa.py_buffer(json.dumps({"store_id": self.store_id, "end_byte_offset": end, "verdicts": {"stored": len(steps), "replayed": 0, "conflict": 0, "gap": 0, "late": 0, "unproven": 0, "dropped": 0}}).encode()))

    def seen(self, steps: range) -> int:
        """How many batches arrived that begin at the first of `steps`. A batch sent again after
        more lines were written holds those lines too, so it is known by where it begins."""
        with self.lock:
            return sum(1 for batch in self.batches if batch["steps"][0] == steps[0])

    def stop(self) -> None:
        self.shutdown()
        self._thread.join(10)


@pytest.fixture
def server():
    running: list[Refusing] = []

    def start(answer):
        one = Refusing(B[0], answer)
        running.append(one)
        return one

    yield start
    for one in running:
        one.stop()


def the_run(tmp_path: Path, server: Refusing) -> dict:
    """Write A and wait for it to be confirmed; write B and wait until it has been refused; write C.
    Returns the byte offsets and the sender."""
    path = tmp_path / "run-a.rank0.jsonl"
    sender = FlightSender(path, server.endpoint, "run-a", 0, batch_seconds=0.05, poll_seconds=0.02, backoff_cap=0.2)
    append(path, [record(step) for step in A])
    wait_for(lambda: server.held == path.stat().st_size)
    after_a = path.stat().st_size
    wait_for(lambda: (read_binding(offset_path(path)) or {}).get("offset") == after_a)
    append(path, [record(step) for step in B])
    after_b = path.stat().st_size
    wait_for(lambda: server.seen(B) >= 1)
    append(path, [record(step) for step in C])
    return {"path": path, "sender": sender, "after_a": after_a, "after_b": after_b, "after_c": path.stat().st_size}


def test_a_confirmed_refusal_moves_the_offset_to_the_end_of_the_refused_bytes(tmp_path, server, capfd):
    """The offset moves past B, and the close is no success: B is not stored. Until Dec 4, 2026 the close
    returned True here. The refusal is said once when it comes, and the close adds no line of its own."""
    one = server("exact")
    run = the_run(tmp_path, one)
    wait_for(lambda: one.held == run["after_c"], timeout=5.0)
    assert run["sender"].close(timeout=5.0) is False     # B is not stored: no success, though the offset moved
    said = capfd.readouterr().err
    assert said.count("for good") == 1 and "not confirmed" not in said, said
    assert one.stored == [*A, *C]                       # only A and C are stored
    assert one.seen(B) == 1                             # B was sent once and not again
    assert [b["steps"] for b in one.batches] == [list(A), list(B), list(C)]
    assert one.batches[2]["start"] == run["after_b"]    # C was sent from the end of the refused bytes
    assert one.batches[2]["end"] == run["after_c"]      # and held C's bytes only: those after B's end
    assert read_binding(offset_path(run["path"]))["offset"] == run["after_c"]
    assert run["sender"].refused_batches == 1


@pytest.mark.parametrize("answer", [None, "other", "start", "end"],
                         ids=["no_answer", "an_answer_for_another_range", "only_the_start_is_wrong", "only_the_end_is_wrong"])
def test_a_refusal_that_is_lost_or_names_another_range_keeps_the_last_confirmed_offset(tmp_path, server, answer):
    """Holds today, and must go on holding: nothing but a confirmation that names the sender's own
    byte range moves its offset past bytes the server did not store."""
    one = server(answer)
    run = the_run(tmp_path, one)
    wait_for(lambda: one.seen(B) >= 3)                  # the same bytes go again, at the backoff
    assert read_binding(offset_path(run["path"]))["offset"] == run["after_a"]
    assert one.stored == list(A) and one.seen(C) == 0   # no batch began past the refused bytes
    assert all(b["start"] == run["after_a"] for b in one.batches if b["steps"][0] == B[0])
    assert run["sender"].close(timeout=1.0) is False
    assert read_binding(offset_path(run["path"]))["offset"] == run["after_a"]


def test_a_refusal_stays_in_the_offset_file_so_every_later_send_of_the_file_returns_false(tmp_path, server, capfd):
    """The server never stored B. Until Dec 4, 2026 a later send_file of the same file, and a fresh sender on it, returned
    True: the refusal was counted by the first sender only. The offset file now keeps the count (`refused`), so each
    later close says False and why. A send from the first byte to another server clears it, said once."""
    from tensorquill.flight import send_file

    one = server("exact")
    run = the_run(tmp_path, one)
    wait_for(lambda: one.held == run["after_c"], timeout=5.0)
    assert run["sender"].close(timeout=5.0) is False
    assert read_binding(offset_path(run["path"]))["refused"] == 1
    capfd.readouterr()
    assert send_file(run["path"], one.endpoint, "run-a", 0, timeout=5.0) is False
    again = FlightSender(run["path"], one.endpoint, "run-a", 0, poll_seconds=0.02)
    assert again.close(timeout=5.0) is False and again.refused_in_file == 1 and again.refused_batches == 0
    said = capfd.readouterr().err
    assert said.count("when an earlier send of this file reached it") == 2, said
    assert one.stored == [*A, *C] and one.seen(B) == 1          # B was never sent again, nor stored
    assert read_binding(offset_path(run["path"]))["refused"] == 1

    other = Refusing(-1, None)                                  # another server, which takes every step
    try:
        assert send_file(run["path"], other.endpoint, "run-a", 0, timeout=10.0) is True
        assert other.stored == [*A, *B, *C]
    finally:
        other.stop()
    said = capfd.readouterr().err
    assert said.count("refused for good where its offset was saved") == 1, said
    assert "refused" not in read_binding(offset_path(run["path"]))


@pytest.mark.parametrize("ack, refused, batches, acked, outcome", [
    # an empty range at the ack, for the batch from 0 to 976 the server already holds by its offset: nothing confirmed
    (976, (976, 976), {976: 0}, 0, (0, False)),
    # a range covering the batch just sent, from the confirmed offset: counted, the sender goes on from its end
    (976, (976, 2000), {2000: 976}, 976, (976, True)),
    # a range covering part of the batch: the server holds what is before it, the rest is counted
    (976, (976, 6181), {6181: 0}, 0, (976, True)),
    # the same with an earlier batch of this sender still unconfirmed before it
    (976, (976, 6181), {500: 0, 6181: 500}, 0, (976, True)),
    # a range past the batch, ending at no batch of this sender: nothing of the batch confirmed, nothing counted
    (976, (2000, 3000), {976: 0}, 0, (0, False)),
    # an ack below the batch's start, the range covering the batch from the confirmed offset: counted
    (500, (976, 2000), {2000: 976}, 976, (500, True)),
    # a range that starts before the batch, below the confirmed offset: names bytes that are not this batch's
    (500, (500, 2000), {2000: 976}, 976, (500, False)),
    # a range that cannot be read
    (976, ("x", 2000), {2000: 976}, 976, (976, False)),
])
def test_the_one_rule_of_a_refusal_s_answer(ack, refused, batches, acked, outcome):
    """`flight.refusal_outcome`: what a message that refuses a batch confirms and whether it counts the refusal."""
    from tensorquill.flight import refusal_outcome

    assert refusal_outcome(ack, {"start_byte_offset": refused[0], "end_byte_offset": refused[1]}, batches, acked) == outcome
