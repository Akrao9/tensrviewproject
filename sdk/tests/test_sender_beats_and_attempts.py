"""Lane W1's sender rows: C03's SDK half (the heartbeat after capture stops) and contract 1's sender part
(`sender_attempt`, and a refused beat or batch retried), with this sender against a server built before
wave W.

Written first, before the fix, against `main` at 66b52d7. Each test says whether it fails there
(fail-before) or guards behaviour the fix must keep (guard).

- C03, SDK half (contract 3, signed): after capture stops, every beat carries
  `"capture_stopped": "<reason>"` (`sink_error`, `writer_behind`, `close_timeout`) and no `stack`; the
  stop sends a beat at once, and `Heartbeat.close()` sends one bounded last beat if it was not yet sent.
- Contract 1, the sender's part (signed): each batch's `app_metadata` names `sender_attempt`. A beat or
  batch the server refuses as UNAVAILABLE is handled as today, which the contract keeps: the heartbeat
  retries with the same attempt at its next beat, silently; the sender prints one line per outage and
  resends from the acknowledged offset.

The heartbeat key is signed off. The heartbeat and sender tests skip without pyarrow; the two tests
against an older server skip when `TENSORQUILL_SERVER_BIN` names no server binary.
"""

from __future__ import annotations

import json
import threading
import time
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture
from _said import nothing_said

DEADLINE = 20.0  # seconds: a call that waits for good never returns, so a deadline is the only way to see it
STOPPED = "capture_stopped"  # heartbeat key, contract 3


# --- C03, SDK half: the heartbeat after capture stops -------------------------------------------


def _beat_server(fail_beats: int = 0, fail_batches: int = 0):
    """An in-process stand-in for the server that keeps every heartbeat body, every batch's metadata and
    rows, and acks every batch. The first `fail_beats` heartbeats and the first `fail_batches` batches get
    a retryable failure (UNAVAILABLE), as the server answers when it cannot write `attempts.json`
    (contract 1, the author's amendment 2): such a beat or batch is not taken."""
    pa = pytest.importorskip("pyarrow")
    flight = pytest.importorskip("pyarrow.flight")

    class Beats(flight.FlightServerBase):
        def __init__(self) -> None:
            super().__init__("grpc://127.0.0.1:0")
            self.beats: list[dict] = []
            self.refused_beats: list[dict] = []
            self.metadata: list[dict] = []  # each batch taken: its app_metadata
            self.rows: list[dict] = []
            self.refused_batches = 0
            self.seen = threading.Condition()

        def do_action(self, context, action):
            if action.type == "heartbeat":
                beat = json.loads(action.body.to_pybytes())
                with self.seen:
                    if len(self.refused_beats) < fail_beats:
                        self.refused_beats.append(beat)
                        self.seen.notify_all()
                        raise flight.FlightUnavailableError("could not write attempts.json")
                    self.beats.append(beat)
                    self.seen.notify_all()
            return iter(())

        def do_put(self, context, descriptor, reader, writer):
            while True:
                try:
                    chunk = reader.read_chunk()
                except StopIteration:
                    return
                metadata = json.loads(chunk.app_metadata.to_pybytes())
                with self.seen:
                    if self.refused_batches < fail_batches:
                        self.refused_batches += 1
                        self.seen.notify_all()
                        raise flight.FlightUnavailableError("could not write attempts.json")
                    self.metadata.append(metadata)
                    self.rows.extend(chunk.data.to_pylist())
                    self.seen.notify_all()
                rows = chunk.data.num_rows if chunk.data is not None else 0
                # Every row accounted for, as a server of the proof answers (close() is True only then, Dec 5, 2026).
                writer.write(pa.py_buffer(json.dumps({"store_id": "store-test", "end_byte_offset": metadata["end_byte_offset"],
                                                      "verdicts": {"stored": rows, "replayed": 0, "conflict": 0, "gap": 0, "late": 0, "unproven": 0, "dropped": 0}}).encode()))

        def wait_for(self, condition, timeout: float = DEADLINE) -> bool:
            with self.seen:
                return self.seen.wait_for(lambda: condition(list(self.beats)), timeout)

        def wait_until(self, condition, timeout: float = DEADLINE) -> bool:
            with self.seen:
                return self.seen.wait_for(condition, timeout)

    return Beats()


class FailingJsonl(tensorquill.JsonlSink):
    """Writes its first `good` blocks, then raises, as a disk that fills up."""

    def __init__(self, path: Path, good: int) -> None:
        super().__init__(path)
        self.good = good

    def write(self, records):
        if self.good <= 0:
            raise OSError("disk gone")
        self.good -= 1
        super().write(records)


def _streamed_session_that_stops(tmp_path, server, heartbeat_seconds: float = 60.0, stack_seconds=None):
    """A streamed session whose sink fails at its second write, stepped until capture has stopped. With one
    beat a minute (the default here) any later beat is one sent at once. Returns it, its model and the beats
    taken before the stop."""
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(
            model, run_id="w1-stop", every=1, sink=FailingJsonl(tmp_path / "w1-stop.rank0.jsonl", good=1),
            endpoint=f"grpc://127.0.0.1:{server.port}", heartbeat_seconds=heartbeat_seconds, stack_seconds=stack_seconds,
        )
        assert server.wait_for(lambda beats: any("work" in b for b in beats)), "no beat named the session's work"
        live = list(server.beats)
        deadline = time.monotonic() + DEADLINE
        while not session._stopped and time.monotonic() < deadline:
            opt.zero_grad()
            model(torch.ones(2, 4)).sum().backward()
            opt.step()
            if session._error is None:
                time.sleep(0.01)  # the writer's turn
    assert session._stopped, "capture did not stop"
    return session, model, live


def _close(session) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session.close()


def test_c03_after_capture_stops_a_beat_saying_so_goes_at_once(tmp_path):
    """Fail-before: no beat is sent at the stop, and none says `capture_stopped`. Live beats never carry it."""
    server = _beat_server()
    try:
        session, model, live = _streamed_session_that_stops(tmp_path, server)
        told = server.wait_for(lambda beats: any(STOPPED in b for b in beats), timeout=10.0)
        _close(session)
        assert not any(STOPPED in b for b in live)
        assert told, "no heartbeat said capture_stopped within 10 s of the stop (the interval is 60 s)"
        stopped = [b for b in server.beats if STOPPED in b]
        assert stopped[0][STOPPED] == "sink_error" and stopped[0]["attempt"] == session.attempt
    finally:
        server.shutdown()


def test_c03_every_beat_after_the_stop_says_so_and_none_carries_a_stack(tmp_path):
    """Contract 3: the key goes on every beat after the stop, so a restarted server learns it again, and no
    beat of a stopped session carries `stack` (its work stands still while training goes on normally).
    Beats every 0.1 s and stacks after 0.05 s of no work, so on base the stopped beats would carry stacks.
    Fail-before."""
    server = _beat_server()
    try:
        session, model, live = _streamed_session_that_stops(tmp_path, server, heartbeat_seconds=0.1,
                                                            stack_seconds=0.05)
        told = server.wait_for(lambda beats: sum(STOPPED in b for b in beats) >= 4, timeout=10.0)
        _close(session)
        assert told, "fewer than four beats said capture_stopped"
        first = next(i for i, b in enumerate(server.beats) if STOPPED in b)
        after = server.beats[first:]
        assert all(b.get(STOPPED) == "sink_error" for b in after)
        assert not any("stack" in b for b in after)
    finally:
        server.shutdown()


def test_c03_a_stop_followed_at_once_by_close_still_delivers_the_stopped_beat(tmp_path):
    """Fail-before. `Heartbeat.close` ends its loop without a last beat; the stopped state must reach the
    server before the session's heartbeat ends, so a closed stopped attempt reads unlike a finished one."""
    server = _beat_server()
    try:
        session, model, live = _streamed_session_that_stops(tmp_path, server)
        _close(session)
        assert [b[STOPPED] for b in server.beats if STOPPED in b][:1] == ["sink_error"], \
            "close() ended the heartbeat before the stop was told"
    finally:
        server.shutdown()


def test_c03_a_writer_a_full_queue_behind_is_told_as_writer_behind(tmp_path, monkeypatch):
    """Fail-before. A sink that stalls (not fails) with a queue of two steps: capture stops as `_put` finds the
    queue full, and the beat says `writer_behind`."""
    monkeypatch.setattr(capture, "QUEUE_STEPS", 2, raising=False)
    release = threading.Event()

    class Stalling(tensorquill.JsonlSink):
        def write(self, records):
            release.wait()
            super().write(records)

    server = _beat_server()
    try:
        model = nn.Linear(4, 4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            session = tensorquill.init(model, run_id="w1-behind", every=1, sink=Stalling(tmp_path / "b.rank0.jsonl"),
                                       endpoint=f"grpc://127.0.0.1:{server.port}", heartbeat_seconds=60.0,
                                       stack_seconds=None)
            deadline = time.monotonic() + DEADLINE
            while not session._stopped and time.monotonic() < deadline:
                _train(model, 1)
        assert session._stopped, "capture did not stop"
        told = server.wait_for(lambda beats: any(STOPPED in b for b in beats), timeout=10.0)
        release.set()
        _close(session)
        assert told and [b[STOPPED] for b in server.beats if STOPPED in b][0] == "writer_behind"
    finally:
        release.set()
        server.shutdown()


def test_c03_a_close_that_runs_out_of_time_is_told_as_close_timeout(tmp_path, monkeypatch):
    """Fail-before. The writer is still in the sink when close()'s deadline passes: capture stops at close,
    and the bounded last beat says `close_timeout`."""
    monkeypatch.setattr(capture, "CLOSE_SECONDS", 0.3)
    release = threading.Event()

    class Slow(tensorquill.JsonlSink):
        def write(self, records):
            release.wait()
            super().write(records)

    server = _beat_server()
    try:
        model = nn.Linear(4, 4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            session = tensorquill.init(model, run_id="w1-close", every=50, sink=Slow(tmp_path / "c.rank0.jsonl"),
                                       endpoint=f"grpc://127.0.0.1:{server.port}", heartbeat_seconds=60.0,
                                       stack_seconds=None, auto_step=False)
            session.step()
            session.close()
        release.set()
        # close() leaves a sink the writer is still in open, by design: once released, the test closes it.
        session._worker.join(DEADLINE)
        session._sink._sink.close()
        assert session._stopped
        assert [b[STOPPED] for b in server.beats if STOPPED in b][:1] == ["close_timeout"]
    finally:
        release.set()
        server.shutdown()


def test_c03_training_goes_on_after_the_stop_and_nothing_raises(tmp_path):
    """Guard: the stopped beat is sent from the heartbeat's thread; training is neither held nor raised into."""
    server = _beat_server()
    try:
        session, model, live = _streamed_session_that_stops(tmp_path, server)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for _ in range(5):
                model(torch.ones(2, 4)).sum().backward()
            session.set_phase("eval")
            session.close()
    finally:
        server.shutdown()


# --- Contract 1, the sender's part: `sender_attempt`, and a refused beat or batch is retried -----


def _train(model, steps: int) -> None:
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(steps):
        opt.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        opt.step()


def _streamed(server, path: Path, run_id: str = "w1-claim", **options):
    model = nn.Linear(4, 4)
    options = {"heartbeat_seconds": 60.0, "stack_seconds": None, **options}
    session = tensorquill.init(model, run_id=run_id, every=1, sink=tensorquill.JsonlSink(path),
                               endpoint=f"grpc://127.0.0.1:{server.port}", **options)
    return session, model


def test_contract1_every_batch_names_the_attempt_of_the_session_that_sends_it(tmp_path):
    """Fail-before: no batch's metadata names `sender_attempt`."""
    server = _beat_server()
    try:
        session, model = _streamed(server, tmp_path / "w1-claim.rank0.jsonl")
        _train(model, 6)
        session.close()
        assert server.metadata and {r["attempt"] for r in server.rows} == {session.attempt}
        assert [m.get("sender_attempt") for m in server.metadata] == [session.attempt] * len(server.metadata)
        assert {b.get("attempt") for b in server.beats} == {session.attempt}  # the same attempt the beats claim
    finally:
        server.shutdown()


def test_contract1_an_earlier_attempts_backlog_goes_under_the_sending_sessions_attempt(tmp_path):
    """The contract's backlog case: a session streams a file that still holds an earlier attempt's unsent
    rows. Those rows keep their own `attempt`; the batches name the session sending them, so the server
    places the earlier attempt just before it (rule 3). Fail-before."""
    path = tmp_path / "w1-claim.rank0.jsonl"
    model = nn.Linear(4, 4)
    first = tensorquill.init(model, run_id="w1-claim", every=1, sink=tensorquill.JsonlSink(path))  # not streamed
    _train(model, 3)
    first.close()
    server = _beat_server()
    try:
        session, model = _streamed(server, path)
        _train(model, 3)
        session.close()
        attempts = [r["attempt"] for r in server.rows]
        assert first.attempt in attempts and session.attempt in attempts and first.attempt != session.attempt
        assert {m.get("sender_attempt") for m in server.metadata} == {session.attempt}
    finally:
        server.shutdown()


def test_contract1_a_sender_with_no_heartbeat_still_names_its_attempt(tmp_path):
    """Fail-before. With `heartbeat_seconds=None` the batches are the only claim the server gets."""
    server = _beat_server()
    try:
        session, model = _streamed(server, tmp_path / "w1-claim.rank0.jsonl", heartbeat_seconds=None)
        _train(model, 4)
        session.close()
        assert not server.beats and server.metadata
        assert {m.get("sender_attempt") for m in server.metadata} == {session.attempt}
    finally:
        server.shutdown()


def test_contract1_a_refused_claim_is_sent_again_at_the_next_beat_silently(tmp_path, capfd):
    """Contract 1 keeps today's handling of a beat the server refuses as UNAVAILABLE (it could not write the
    attempt order): the heartbeat catches it, and its next beat, one interval later, names the same attempt.
    Nothing is printed or raised, the stream still opens, and training goes on. Guard."""
    server = _beat_server(fail_beats=2)
    try:
        with nothing_said():
            # quiet=True: the records file's lines are init's, not the sender's, which says nothing here.
            session, model = _streamed(server, tmp_path / "w1-claim.rank0.jsonl", heartbeat_seconds=0.2, quiet=True)
            _train(model, 5)
            claimed = server.wait_for(lambda beats: any(b.get("attempt") == session.attempt for b in beats))
            _train(model, 5)
            session.close()
        assert claimed, "the refused claim was not sent again"
        assert [b.get("attempt") for b in server.refused_beats] == [session.attempt] * 2
        assert sorted({r["step"] for r in server.rows}) == list(range(10))
        assert session.writer_error is None
        assert "tensorquill" not in capfd.readouterr().err
    finally:
        server.shutdown()


def test_contract1_a_refused_batch_is_retried_and_every_row_arrives(tmp_path, capfd):
    """Guard: a batch refused as UNAVAILABLE is handled as today, which contract 1 keeps. The sender says so
    once per outage on stderr and resends from the acknowledged offset with backoff; capture does not stop,
    training goes on, and nothing raises. The rows are waited for before close(), so the outage is a
    streaming one (at close() the sender reports on its own)."""
    server = _beat_server(fail_batches=2)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            session, model = _streamed(server, tmp_path / "w1-claim.rank0.jsonl")
            _train(model, 10)
            arrived = server.wait_until(lambda: {r["step"] for r in server.rows} >= set(range(9)))
            session.close()
        assert arrived and server.refused_batches == 2
        assert sorted({r["step"] for r in server.rows}) == list(range(10))
        assert session.writer_error is None
        assert capfd.readouterr().err.count("is failing") == 1
    finally:
        server.shutdown()


# --- Mixed versions: this sender against a server built before wave W -----------------------------


def _named_server(tmp_path):
    """The server binary `TENSORQUILL_SERVER_BIN` names (for these tests, the one built from `main` before
    wave W: `wave-vw/bin/tensorquill-server-main`), started on a free port; skipped when none is named."""
    import os
    import subprocess

    binary = os.environ.get("TENSORQUILL_SERVER_BIN")
    if not binary:
        pytest.skip("TENSORQUILL_SERVER_BIN names no server binary")
    pytest.importorskip("pyarrow")
    env = {k: v for k, v in os.environ.items() if k != "TENSORQUILL_TOKEN"}
    process = subprocess.Popen([binary, "--listen", "127.0.0.1:0", "--store", str(tmp_path / "store")],
                               stdout=subprocess.PIPE, text=True, env=env)
    port = int(process.stdout.readline().rsplit(":", 1)[1])
    return process, f"grpc://127.0.0.1:{port}"


def _stop_server(process) -> None:
    import signal

    process.send_signal(signal.SIGTERM)
    process.wait(20)
    process.stdout.close()


def test_mixed_versions_batches_naming_sender_attempt_are_stored_by_an_older_server(tmp_path):
    """Contract 1's compatibility: a server that does not know `sender_attempt` ignores it and stores
    every batch. Passes on base too (no key sent there)."""
    process, endpoint = _named_server(tmp_path)
    try:
        model = nn.Linear(4, 4)
        path = tmp_path / "w1-mixed.rank0.jsonl"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            session = tensorquill.init(model, run_id="w1-mixed", every=1, sink=tensorquill.JsonlSink(path),
                                       endpoint=endpoint, heartbeat_seconds=0.2, stack_seconds=None)
            _train(model, 6)
            sender = session._sink.sender
            session.close()
        assert sender.acked_offset == path.stat().st_size, "the server did not store every batch"
        assert session.writer_error is None
    finally:
        _stop_server(process)


def test_mixed_versions_an_older_server_takes_the_capture_stopped_beat_and_nothing_raises(tmp_path):
    """Contract 3's compatibility: a server whose heartbeat has no `capture_stopped` field accepts the beat
    (no `deny_unknown_fields`), and training goes on. Fail-before on the "a stopped beat was taken" half."""
    process, endpoint = _named_server(tmp_path)
    try:
        model = nn.Linear(4, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            session = tensorquill.init(model, run_id="w1-mixed-stop", every=1,
                                       sink=FailingJsonl(tmp_path / "w1-mixed-stop.rank0.jsonl", good=2),
                                       endpoint=endpoint, heartbeat_seconds=60.0, stack_seconds=None)
            beat = session._sink.heartbeat
            deadline = time.monotonic() + DEADLINE
            while not session._stopped and time.monotonic() < deadline:
                opt.zero_grad()
                model(torch.ones(2, 4)).sum().backward()
                opt.step()
                if session._error is None:
                    time.sleep(0.01)  # the writer's turn
            assert session._stopped
            for _ in range(5):
                _train(model, 1)  # training goes on
            session.close()
        assert getattr(beat, "_stop_told", False), "no beat carrying capture_stopped was taken by the server"
    finally:
        _stop_server(process)