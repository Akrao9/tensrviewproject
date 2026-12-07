"""Joined checks of wave AD's trial tree: what no lane could run in its own tree, and what the
author asked the trial to show.

2. RS10 joined: the real server delivers the refusal and the production `FlightSender` resumes at
   the right byte. The sender builds every batch from one schema, so the refused batch is made by
   giving it, for that one batch, a schema whose `step` column is text; everything else is the
   production path on both sides. Reconnecting to a running server passes. The same run across a
   restart of the server itself is here too, stopped and killed, as the regression for the
   follow-up: its safe half passed before it, and the half it fixed (wave AE) passes now.
4. A long-lived all-ranks watcher on a live server's store gives, after each change, what a watcher
   that has seen nothing before gives. The ranks' reports are the judge's, written beside a server
   started through `python -m tensorquill serve`.

Parts 1 and 3 compared the Rust detectors with the Python ones and went with the Rust detectors.
All need the built server.
"""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

pytest.importorskip("pyarrow.flight")

from tensorquill import evidence as ev  # noqa: E402
from tensorquill import flight, flight_proof, flight_sender  # noqa: E402
from tensorquill.flight import FlightSender, offset_path, read_binding, send_file  # noqa: E402

from test_flight import append, record as sender_record, wait_for  # noqa: E402
from test_flight_e2e import BINARY, Server, stored_records  # noqa: E402
from test_streamed_record_sets import FAST, RUN, record, wobble  # noqa: E402
from test_watch_all_ranks import Run, look, steady  # noqa: E402

pytestmark = pytest.mark.skipif(BINARY is None, reason="tensorquill-server is not built")


# --- 2 ------------------------------------------------------------------------------------------


def test_a_store_query_is_answered_whatever_its_columns_and_is_not_a_refused_batch(tmp_path):
    """The narrow fix of wave AD's trial. A batch of no rows with an end offset of 0 is the sender's
    question for the store. It is answered before any column is looked at, counts no refusal and
    moves no offset; a batch with rows and the same columns is refused as before.
    Fail before the fix: the query's stream ended with the refusal, and it was counted."""
    import pyarrow as pa
    import pyarrow.flight as pa_flight
    from conftest import ProofSource

    store = tmp_path / "store"
    server = Server(store, 0, *FAST)
    text = pa.schema([pa.field("step", pa.string(), nullable=False) if f.name == "step" else f for f in flight.flight_schema()])
    query, proof = ProofSource("query").prove(pa.RecordBatch.from_pylist([], schema=text), 0)
    client = pa_flight.FlightClient(server.endpoint)
    try:
        writer, reader = client.do_put(pa_flight.FlightDescriptor.for_path("runs", "query", "rank=0"), query.schema,
                                       pa_flight.FlightCallOptions(timeout=30.0))
        metadata = {"schema_version": flight.SCHEMA_VERSION, "run_id": "query", "rank": 0, "end_byte_offset": 0,
                    "min_step": None, "max_step": None, **proof}
        writer.write_with_metadata(query, pa.py_buffer(json.dumps(metadata).encode()))
        answer = json.loads(reader.read().to_pybytes())
        assert answer["end_byte_offset"] == 0 and "refused" not in answer and answer.get("store_id")
        writer.done_writing()
        while reader.read() is not None:
            pass
        writer.close()
    finally:
        client.close()
        server.terminate()
    status_file = store / "runs" / "query" / "watchdog.json"
    if status_file.exists():
        assert all("refused_batches" not in rank for rank in json.loads(status_file.read_text()).get("ranks", []))


def test_rs10_joined_the_real_server_refuses_and_the_production_sender_resumes_at_the_right_byte(tmp_path, monkeypatch):
    """The author's run with the production sender on both sides of each disconnect, against the
    real server. A is stored. The sender returns with its saved offset: its store query is answered,
    and it sends B, whose `step` column is text; the server confirms the refusal of exactly B's
    bytes, and the sender moves its offset across those bytes and no further. It returns again and
    sends C, which is stored. Only A and C are stored, and B is counted once on each side.

    The sender builds every batch from one schema, so B is made by giving it, for the life of the
    second sender, a schema whose `step` is text; everything else is the production path."""
    import pyarrow as pa

    store, path = tmp_path / "store", tmp_path / "run-a.rank0.jsonl"
    server = Server(store, 0, *FAST)   # parts written at once, so an acknowledgement does not wait for the flush interval
    good_schema, good_rows = flight.flight_schema, flight.rows_to_send
    text = pa.schema([pa.field("step", pa.string(), nullable=False) if f.name == "step" else f for f in good_schema()])

    def text_rows(records, schema, *more):
        batch, steps, *rest = good_rows(records, good_schema(), *more)
        at = batch.schema.get_field_index("step")
        table = pa.Table.from_batches([batch]).set_column(at, text.field("step"), pa.array([str(s) for s in steps], pa.string()))
        return (table.to_batches()[0], steps, *rest)

    def sender():
        return FlightSender(path, server.endpoint, "run-a", 0, batch_seconds=0.05, poll_seconds=0.02, backoff_cap=0.2)

    saved = lambda: (read_binding(offset_path(path)) or {}).get("offset")
    try:
        append(path, [sender_record(step) for step in range(0, 3)])                       # A
        assert sender().close(timeout=10.0) is True and saved() == path.stat().st_size
        monkeypatch.setattr(flight_sender, "flight_schema", lambda: text)                  # B, from a sender that returned
        monkeypatch.setattr(flight_proof, "flight_schema", lambda: text)
        monkeypatch.setattr(flight_proof, "rows_to_send", text_rows)
        append(path, [sender_record(step) for step in range(3, 5)])
        after_b = path.stat().st_size
        after_a = saved()
        second = sender()                                                                   # starts with a saved offset: it asks first
        try:
            wait_for(lambda: second.refused_batches == 1, timeout=15.0)
            assert second.last_refused == {**second.last_refused, "start_byte_offset": after_a, "end_byte_offset": after_b,
                                           "column": "step"}
            assert saved() == after_b                                                      # across the refused bytes, and no further
        finally:
            second.close(timeout=2.0)
        assert second.refused_batches == 1 and saved() == after_b
        monkeypatch.setattr(flight_sender, "flight_schema", good_schema)                   # C, from a sender that returned again
        monkeypatch.setattr(flight_proof, "flight_schema", good_schema)
        monkeypatch.setattr(flight_proof, "rows_to_send", good_rows)
        append(path, [sender_record(step) for step in range(5, 8)])
        last = sender()
        assert last.close(timeout=10.0) is False and saved() == path.stat().st_size   # all confirmed, B not stored
        assert last.refused_in_file == 1
    finally:
        server.terminate()
    assert sorted(int(r["step"]) for r in stored_records(store, "run-a")) == [0, 1, 2, 5, 6, 7]   # only A and C
    status = json.loads((store / "runs" / "run-a" / "watchdog.json").read_text())
    entry = next(r for r in status["ranks"] if r["rank"] == 0)
    assert (entry.get("refused_batches"), entry.get("refused_batch_keys")) == (1, {"step": 1})


@pytest.fixture(scope="module", params=["terminate", "kill"])
def across_a_server_restart(tmp_path_factory, request):
    """RS10's open part, as one run (the regression for the follow-up, built in wave AE). A is
    stored and the sender's offset saved. The server stops (SIGTERM, or SIGKILL: whatever was only
    in its memory is gone) and a new one starts on the same store. The sender returns and sends B,
    whose `step` column is text, which the server refuses. Then a sender returns once more with C.
    What each side said is returned; the two tests below read it.

    B is made as in the joined test above, by a schema given to the second sender alone, so the
    third sender, which has the real schema, can send B's bytes again if its offset still stands
    before them: that is how a sender that did not move shows in what is stored."""
    import pyarrow as pa

    tmp = tmp_path_factory.mktemp(f"rs10-restart-{request.param}")
    store, path = tmp / "store", tmp / "run-a.rank0.jsonl"
    good_schema, good_rows, refusal = flight.flight_schema, flight.rows_to_send, FlightSender._refusal
    text = pa.schema([pa.field("step", pa.string(), nullable=False) if f.name == "step" else f for f in good_schema()])
    named: list[Any] = []   # every refusal the server told the sender, as it came

    def text_rows(records, schema, *more):
        batch, steps, *rest = good_rows(records, good_schema(), *more)
        at = batch.schema.get_field_index("step")
        table = pa.Table.from_batches([batch]).set_column(at, text.field("step"), pa.array([str(s) for s in steps], pa.string()))
        return (table.to_batches()[0], steps, *rest)

    def heard(self, refused):
        named.append(refused)
        return refusal(self, refused)

    def sender(server):
        return FlightSender(path, server.endpoint, "run-a", 0, batch_seconds=0.05, poll_seconds=0.02, backoff_cap=0.2)

    saved = lambda: (read_binding(offset_path(path)) or {}).get("offset")
    seen: dict[str, Any] = {}
    server = Server(store, 0, *FAST)
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(FlightSender, "_refusal", heard)
            append(path, [sender_record(step) for step in range(0, 3)])                    # A
            assert sender(server).close(timeout=10.0) is True
            seen["after_a"] = saved()
            assert seen["after_a"] == path.stat().st_size
            getattr(server, request.param)()                                                # the server itself restarts
            seen["stored_at_restart"] = sorted(int(r["step"]) for r in stored_records(store, "run-a"))
            server = Server(store, 0, *FAST)
            patch.setattr(flight_sender, "flight_schema", lambda: text)                     # B, from a sender that returned
            patch.setattr(flight_proof, "flight_schema", lambda: text)
            patch.setattr(flight_proof, "rows_to_send", text_rows)
            append(path, [sender_record(step) for step in range(3, 5)])
            seen["after_b"] = path.stat().st_size
            second = sender(server)
            try:
                wait_for(lambda: bool(named), timeout=15.0)                                 # its query was answered, and B refused
            finally:
                second.close(timeout=2.0)
            seen.update(named=list(named), counted_by_sender=second.refused_batches, saved_after_b=saved())
            patch.setattr(flight_sender, "flight_schema", good_schema)                      # C, from a sender that returned again
            patch.setattr(flight_proof, "flight_schema", good_schema)
            patch.setattr(flight_proof, "rows_to_send", good_rows)
            append(path, [sender_record(step) for step in range(5, 8)])
            returning = sender(server)
            seen["c_sent"] = returning.close(timeout=10.0)
            seen["refused_in_file"] = returning.refused_in_file
            seen.update(saved_at_end=saved(), size=path.stat().st_size)
    finally:
        server.terminate()
    seen["stored"] = sorted(int(r["step"]) for r in stored_records(store, "run-a"))
    status = json.loads((store / "runs" / "run-a" / "watchdog.json").read_text())
    seen["counted_by_server"] = next(r for r in status["ranks"] if r["rank"] == 0).get("refused_batches")
    return seen


@pytest.mark.parametrize("more", [0, 122], ids=["nothing_more", "122_lines_more"])
@pytest.mark.parametrize("memory", ["deleted", "corrupt", "moved"])
def test_rs10_a_resend_from_byte_0_with_no_offset_file_meets_the_refusal_and_says_false(tmp_path, monkeypatch, capfd,
                                                                                       memory, more):
    """The file of the run above sent again from its first byte to the same server with no memory of the first sends:
    its offset file deleted, corrupt, or left behind when the file was moved to another folder. The resent batch (bytes
    0 to the end of C, one batch) is refused for good again, and the server answers
    `{"end_byte_offset": 0, "refused": {"start_byte_offset": E, "end_byte_offset": E}}`: nothing acknowledged to this
    stream, and an empty range at the batch's end, because the server holds this same file to there (since Dec 5, 2026;
    before, the outer offset was what the server held of the rank, refused bytes included). Until Dec 4, 2026 the sender took E as an ack of the batch refused in
    the same message, saved it and returned True with steps 3 and 4 never stored. Now a refusal confirms nothing of the
    batch it refuses; the empty range names no batch of this sender, so nothing moves, the bytes go again at the backoff
    and send_file returns False; a live sender sending them again says so once. With 122 lines more, the first batch
    reaches past what the server holds and is answered with a range from there to its end: that is counted as a
    refusal and the sender goes on, refusal after refusal, to the end of the file (`flight.refusal_outcome`), as it
    did before the hold of Dec 4, 2026, which kept it on its first 50 lines. Not covered here, a fault of the server's: the same resend with a schema the server
    takes is acknowledged whole and its steps 3 and 4 dropped as not newer than step 7 (`rows_not_newer`), and the
    sender, told nothing, returns True."""
    import pyarrow as pa

    store, path = tmp_path / "store", tmp_path / "run-a.rank0.jsonl"
    server = Server(store, 0, *FAST)
    good_schema, good_rows = flight.flight_schema, flight.rows_to_send
    text = pa.schema([pa.field("step", pa.string(), nullable=False) if f.name == "step" else f for f in good_schema()])

    def text_rows(records, schema, *more):
        batch, steps, *rest = good_rows(records, good_schema(), *more)
        at = batch.schema.get_field_index("step")
        table = pa.Table.from_batches([batch]).set_column(at, text.field("step"), pa.array([str(s) for s in steps], pa.string()))
        return (table.to_batches()[0], steps, *rest)

    def sender():
        return FlightSender(path, server.endpoint, "run-a", 0, batch_seconds=0.05, poll_seconds=0.02, backoff_cap=0.2)

    try:
        append(path, [sender_record(step) for step in range(0, 3)])                       # A
        assert sender().close(timeout=10.0) is True
        monkeypatch.setattr(flight_sender, "flight_schema", lambda: text)                  # B: refused
        monkeypatch.setattr(flight_proof, "flight_schema", lambda: text)
        monkeypatch.setattr(flight_proof, "rows_to_send", text_rows)
        append(path, [sender_record(step) for step in range(3, 5)])
        second = sender()
        try:
            wait_for(lambda: second.refused_batches == 1, timeout=15.0)
        finally:
            second.close(timeout=2.0)
        monkeypatch.setattr(flight_sender, "flight_schema", good_schema)                   # C: stored
        monkeypatch.setattr(flight_proof, "flight_schema", good_schema)
        monkeypatch.setattr(flight_proof, "rows_to_send", good_rows)
        append(path, [sender_record(step) for step in range(5, 8)])
        assert sender().close(timeout=10.0) is False
        if memory == "deleted":
            offset_path(path).unlink()
        elif memory == "corrupt":
            offset_path(path).write_text("{garbage")
        else:
            moved = tmp_path / "elsewhere" / path.name
            moved.parent.mkdir()
            path.rename(moved)
            path = moved
        assert read_binding(offset_path(path)) == {"offset": 0}
        monkeypatch.setattr(flight_sender, "flight_schema", lambda: text)                  # the same sender's bug, again
        monkeypatch.setattr(flight_proof, "flight_schema", lambda: text)
        monkeypatch.setattr(flight_proof, "rows_to_send", text_rows)
        capfd.readouterr()
        if not more:
            assert send_file(path, server.endpoint, "run-a", 0, timeout=3.0) is False
            assert read_binding(offset_path(path))["offset"] == 0                           # nothing of it confirmed
            live = sender()
            time.sleep(2.0)                                                                 # at a backoff of 0.2 s
            assert live.close(timeout=1.0) is False and read_binding(offset_path(path))["offset"] == 0
            said = capfd.readouterr().err
            assert said.count(f"streaming to {server.endpoint} is failing") == 1, said        # said once, not each time
        else:
            append(path, [sender_record(step) for step in range(8, 8 + more)])
            live = sender()
            wait_for(lambda: read_binding(offset_path(path))["offset"] == path.stat().st_size, timeout=30.0)
            assert live.close(timeout=5.0) is False
            assert live.refused_batches >= 2 and live.refused_in_file == live.refused_batches
            said = capfd.readouterr().err
            assert said.count("for good (column 'step')") == 1, said
    finally:
        server.terminate()
    assert sorted(int(r["step"]) for r in stored_records(store, "run-a")) == [0, 1, 2, 5, 6, 7]


def test_rs10_across_a_server_restart_the_refusal_is_told_and_nothing_is_lost(across_a_server_restart):
    """What holds today across a restart of the server, and must go on holding: A survived the
    restart, the returning sender's query was answered and B's refusal reached it naming B's end
    and its column, the saved offset is at one of the two places it may be (before B, or across
    it), and A and C are both stored in the end."""
    seen = across_a_server_restart
    assert seen["stored_at_restart"] == [0, 1, 2]
    assert seen["named"] and all(isinstance(r, dict) and r.get("end_byte_offset") == seen["after_b"]
                                 and r.get("column") == "step" for r in seen["named"]), seen["named"]
    assert seen["saved_after_b"] in (seen["after_a"], seen["after_b"])
    # Every byte confirmed, B never stored: the offset file's count of refused batches makes the close False (True
    # until Dec 4, 2026).
    assert seen["c_sent"] is False and seen["refused_in_file"] == 1 and seen["saved_at_end"] == seen["size"]
    assert {0, 1, 2, 5, 6, 7} <= set(seen["stored"])
    assert seen["counted_by_server"] == 1


def test_rs10_across_a_server_restart_the_sender_moves_across_the_refused_bytes(across_a_server_restart):
    """What the follow-up made true (wave AE). The refusal names exactly B's bytes, from the offset
    the sender saved before the restart; the sender counts it and moves across those bytes and no
    further; and only A and C are stored. B's metadata states where B begins (`start_byte_offset`),
    and the restarted server, which holds no acknowledged offset for the rank, names the range from
    there.
    Before: the refusal named byte 0 as its start, the sender counted nothing and stayed before B,
    and B's bytes went again (here they were then stored, since the third sender has the real
    schema; a batch the server can never take was sent without end, with nothing behind it stored)."""
    seen = across_a_server_restart
    assert [r.get("start_byte_offset") for r in seen["named"]] == [seen["after_a"]]
    assert seen["counted_by_sender"] == 1 and seen["saved_after_b"] == seen["after_b"]
    assert seen["stored"] == [0, 1, 2, 5, 6, 7]


# --- 4 ------------------------------------------------------------------------------------------

def _more(start: int, stop: int, attempt: int = 1, spike: int | None = None) -> list[dict]:
    return [record(step, attempt, grad_norm=wobble(step) * (8.0 if step == spike else 1.0), lr=[1e-3],
                   scalars={"train/loss": wobble(step, 3)}) for step in range(start, stop)]


def _shape(evidence: dict) -> dict:
    """What an all-ranks view says, without the parts that name the moment it was made."""
    keys = ("judged_ranks", "unknown_ranks", "clean_ranks", "ranks_with_incidents", "incident_groups", "last_step", "kind_checks")
    ranks = [{k: r.get(k) for k in ("rank", "state", "incidents", "attempt", "last_step")} for r in evidence.get("ranks", [])]
    return {**{k: evidence.get(k) for k in keys}, "ranks": ranks}


def test_a_long_lived_all_ranks_watcher_gives_what_a_fresh_one_gives_after_each_change(tmp_path):
    run = Run(tmp_path, *FAST)
    try:
        for rank in range(3):
            run.send(rank, steady(60))

        def late_rows():
            with run.file(2).open("a", encoding="utf-8") as file:   # rows of attempt 1 at steps attempt 2 replaced
                for item in _more(90, 95):
                    file.write(json.dumps({**item, "rank": 2}) + "\n")
            assert send_file(run.file(2), run.server.endpoint, RUN, 2, timeout=30.0)
            time.sleep(1.0)

        changes = [
            lambda: None,
            lambda: [run.send(rank, _more(60, 90, spike=75 if rank == 1 else None)) for rank in range(3)],   # steps appended, one incident
            lambda: run.send(2, _more(90, 110, attempt=2)),                                                 # a new attempt
            late_rows,                                                                                      # late rows of the old one
            lambda: [run.send(rank, _more(90 if rank < 2 else 110, 130, attempt=1 if rank < 2 else 2)) for rank in range(3)],
        ]

        class Fresh:
            looks = checked = 0

            def tick(self) -> None:
                if self.looks < len(changes):
                    changes[self.looks]()
                self.looks += 1

            def look(self, evidence, written, rank=None) -> None:
                fresh, _ = look(run, tmp_path / f"fresh-{self.looks}")
                assert _shape(json.loads(written.read_text())) == _shape(fresh), f"look {self.looks}"
                self.checked += 1

        script = Fresh()
        ev.watch(run.folder, tmp_path / "all.json", interval=0.0, polls=len(changes), rank="all", trigger=script)
        assert script.checked >= 4, f"the watcher wrote on {script.checked} looks"   # a look with nothing new writes nothing
    finally:
        run.server.terminate()
