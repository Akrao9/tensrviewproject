"""Lane FR-3 of the folder route (`WAVE_AS_CONTRACT.md`, kept outside this repository): the SDK's side.

- Section 5.1, the stop notice: a session whose capture stopped leaves `<stem>.stop.json` at `close()` (never
  at the stop, which runs on the training thread), with the stop's reason and step and the file's size; a
  session that opens the file removes it; `sink.read_end_marker` reads it as `capture_stopped`, before the
  end marker, and a notice the file has grown past is no notice.
- Section 5.2, the beat file: `<stem>.beat.json`, rewritten from a thread of the session's own (at start,
  every `heartbeat_seconds`, at a phase change and at a stop), with or without `endpoint=`, off with
  `heartbeat_seconds=None`; a failure is said once and never raised; the file stays at close.
- Section 9, the end message, the SDK's side: a session's stream says `end_version: 1` on every batch and,
  at the sender's own close only, sends the rank's end as `rank_end` on an empty last batch; a sender made
  without a session (`send_file`) sends neither, as before. Today's server ignores both keys.
- Section 9, the `atexit` close (Q3 b): a script that ends without `close()` is closed at exit, `raised`
  with the type after an uncaught exception, `closed` after `sys.exit`; a forked child closes nothing.
- Section 11, the Python reader: a local file's evidence with a stop notice reads `run_end` `capture_stopped`
  and its `run_state` gives the reason `capture_stopped`, as a server's status does for such a rank.

The stream tests need the flight extra, and the ones through the server need its build under
`server/target`; each skips without it, with a reason that says which.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import threading
import time
import warnings
import weakref
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import beatfile, capture, evidence, flight, sink

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAMES = json.loads((HERE / "fixtures" / "folder_route" / "cases.json").read_text())["names"]
DEADLINE = 20.0


def _flight():
    """pyarrow's Flight, or the test skipped as every other file that needs it is: CI's server job fails on
    that skip, so these tests run there."""
    pytest.importorskip("pyarrow.flight")


def _built():
    """The server binary the other server tests use (`test_flight_e2e.BINARY`), or the test skipped with their
    reason, which CI's server job fails on."""
    _flight()
    from test_flight_e2e import BINARY

    if BINARY is None:
        pytest.skip("tensorquill-server is not built")
    return BINARY


def _steps(model, opt, n=1):
    for _ in range(n):
        opt.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        opt.step()


def _model():
    torch.manual_seed(0)
    model = nn.Linear(4, 4)
    return model, torch.optim.SGD(model.parameters(), lr=0.1)


def _wait(condition, timeout=DEADLINE):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


class FailingJsonl(sink.JsonlSink):
    """Writes its first `good` blocks, then raises, as a disk that fills up."""

    def __init__(self, path, good, **kwargs):
        super().__init__(path, **kwargs)
        self.good = good

    def write(self, records):
        if self.good <= 0:
            raise OSError("disk gone")
        self.good -= 1
        super().write(records)


def _stop_by_sink(session, model, opt):
    deadline = time.monotonic() + DEADLINE
    while not session._stopped and time.monotonic() < deadline:
        _steps(model, opt)
        time.sleep(0.01)
    assert session._stopped, "capture did not stop"


# --- Section 5.1: the stop notice ---------------------------------------------------------------------------


def test_the_names_follow_the_cases():
    for stem in ("run-slurm1234.0.rank3", "run-slurm1234.0.rank3.4242"):
        records = Path(f"{stem}.jsonl")
        assert sink.stop_notice_path(records).name == NAMES["stop_notice"].format(stem=stem)
        assert beatfile.beat_file_path(records).name == NAMES["beat_file"].format(stem=stem)
        for made in (sink.stop_notice_path(records), beatfile.beat_file_path(records)):
            assert sink.records_file_parts(made) is None
    assert sink.STOP_MARKER == NAMES["stop_marker"] and beatfile.BEAT_MARKER == NAMES["beat_marker"]
    assert flight.END_VERSION_KEY == NAMES["end_version_key"] and flight.RANK_END_KEY == NAMES["end_key"]


def test_a_stopped_session_leaves_its_stop_notice_and_no_end_marker(tmp_path):
    model, opt = _model()
    path = tmp_path / "fr3-stop.rank0.jsonl"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, run_id="fr3-stop", every=1, sink=FailingJsonl(path, good=1),
                                   heartbeat_seconds=None)
        _stop_by_sink(session, model, opt)
        assert not sink.stop_notice_path(path).exists(), "written at the stop, on the training thread"
        session.close()
    assert not sink.end_marker_path(path).exists()
    notice = json.loads(sink.stop_notice_path(path).read_text())
    assert notice == {"marker": "tensorquill_capture_stopped", "version": 1, "run_id": "fr3-stop", "rank": 0,
                      "attempt": session.attempt, "reason": "sink_error", "step": session._stop_step,
                      "records_bytes": path.stat().st_size}
    assert isinstance(notice["step"], int) and notice["step"] >= 0  # its first block of steps was written
    read = sink.read_end_marker(path)
    assert (read["state"], read["reason"], read["step"], read["attempt"]) == (
        "capture_stopped", "sink_error", notice["step"], session.attempt)
    assert "detail" in read


def test_a_closed_session_leaves_no_stop_notice_and_a_new_session_removes_one(tmp_path):
    model, opt = _model()
    path = tmp_path / "fr3-clear.rank0.jsonl"
    notice = sink.stop_notice_path(path)
    path.write_text("")
    assert sink.write_stop_notice(path, run_id="fr3-clear", rank=0, attempt=1, reason="sink_error", step=None)
    assert sink.read_end_marker(path)["state"] == "capture_stopped"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, run_id="fr3-clear", every=1, sink=sink.JsonlSink(path),
                                   heartbeat_seconds=None)
        assert not notice.exists(), "the session that opens the file removes the earlier stop notice"
        _steps(model, opt, 2)
        session.close()
    assert not notice.exists()
    assert sink.read_end_marker(path)["state"] == "closed"


def test_the_reader_s_order_and_a_notice_that_does_not_hold(tmp_path):
    path = tmp_path / "fr3-read.rank0.jsonl"
    path.write_text('{"step": 0}\n')
    assert sink.write_end_marker(path, run_id="fr3-read", rank=0, attempt=1)
    assert sink.write_stop_notice(path, run_id="fr3-read", rank=0, attempt=1, reason="writer_behind", step=0)
    both = sink.read_end_marker(path)
    assert (both["state"], both["reason"], both["step"]) == ("capture_stopped", "writer_behind", 0)  # step 0 is a step
    with path.open("a") as file:
        file.write('{"step": 1}\n')  # the file grew past both: neither holds
    assert sink.read_end_marker(path)["state"] == "written_after_close"
    assert sink.write_end_marker(path, run_id="fr3-read", rank=0, attempt=2)
    assert sink.read_end_marker(path)["state"] == "closed"  # a stale notice is no notice
    sink.stop_notice_path(path).write_text("not json")
    assert sink.read_end_marker(path)["state"] == "closed"  # nor is one that cannot be read
    sink.stop_notice_path(path).write_text(json.dumps({"marker": "other", "records_bytes": path.stat().st_size}))
    assert sink.read_end_marker(path)["state"] == "closed"


def test_a_stop_notice_that_cannot_be_written_is_said_on_stderr_and_never_raised(tmp_path, caplog, capfd):
    """Said on stderr, never as a warning or a log record: it is written from the writer's thread or one of its
    own, where a warning would land in whatever `catch_warnings` the training thread has open."""
    gone = tmp_path / "gone" / "fr3-gone.rank0.jsonl"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert sink.write_stop_notice(gone, run_id="fr3-gone", rank=0, attempt=1, reason="sink_error", step=3) is False
    assert not caught and not caplog.records
    said = capfd.readouterr().err
    assert said.count("could not write the stop notice") == 1, said
    assert not gone.parent.exists(), "no folder is made for it"


# --- Section 5.2: the beat file -------------------------------------------------------------------------------


def test_the_beat_file_counts_its_writes_and_follows_the_phase_and_the_stop(tmp_path):
    model, opt = _model()
    path = tmp_path / "fr3-beat.rank0.jsonl"
    beat = beatfile.beat_file_path(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, run_id="fr3-beat", every=1, sink=FailingJsonl(path, good=3),
                                   heartbeat_seconds=0.2)
        try:
            assert _wait(beat.exists), "no beat file after the session's start"
            first = json.loads(beat.read_text())
            assert first == {"marker": "tensorquill_beat", "version": 1, "run_id": "fr3-beat", "rank": 0,
                             "attempt": session.attempt, "phase": "train", "work": first["work"],
                             "beat": first["beat"], "interval_seconds": 0.2}
            assert isinstance(first["work"], int) and first["beat"] >= 1
            assert "written_at" not in first and "time" not in json.dumps(first)  # no wall time (D6)
            assert _wait(lambda: json.loads(beat.read_text())["beat"] >= first["beat"] + 2), "the counter stands"
            session.set_phase("eval")
            assert _wait(lambda: json.loads(beat.read_text())["phase"] == "eval"), "the phase change was not written"
            session.set_phase("train")
            _steps(model, opt, 2)
            _stop_by_sink(session, model, opt)
            assert _wait(lambda: json.loads(beat.read_text()).get("capture_stopped") == "sink_error")
            stopped = json.loads(beat.read_text())
            assert stopped["capture_stopped_step"] == session._stop_step
            # Beats go on after the stop (training goes on), each saying so, until close().
            counted = stopped["beat"]
            assert _wait(lambda: json.loads(beat.read_text())["beat"] > counted)
        finally:
            session.close()
    names = [t.name for t in threading.enumerate()]
    assert "tensorquill-beatfile-rank0" not in names, "the beat file's thread outlived close()"
    last = json.loads(beat.read_text())  # left at close, with its last beat
    assert last["capture_stopped"] == "sink_error"


def test_the_beat_file_is_off_with_heartbeat_seconds_none_and_without_a_records_file(tmp_path):
    model, opt = _model()
    path = tmp_path / "fr3-nobeat.rank0.jsonl"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, run_id="fr3-nobeat", every=1, sink=sink.JsonlSink(path),
                                   heartbeat_seconds=None)
        _steps(model, opt, 2)
        session.close()
        memory = tensorquill.init(model, run_id="fr3-memory", every=1, sink=sink.MemorySink())
        assert memory._beat_file is None
        memory.close()
    assert session._beat_file is None and not beatfile.beat_file_path(path).exists()
    assert not [p.name for p in tmp_path.iterdir() if p.name.endswith(beatfile.BEAT_SUFFIX)]


def test_a_second_writer_s_beat_file_is_its_own(tmp_path):
    model, opt = _model()
    path = tmp_path / "fr3-two.rank0.jsonl"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = sink.JsonlSink(path, lock=True)
        try:
            second = sink.JsonlSink(path, lock=True)  # in this one process: the lock is busy, a file of its own
        except Exception:  # noqa: BLE001
            first.close()
            raise
        if second.other_writer is None:
            first.close()
            second.close()
            pytest.skip("no advisory lock on this filesystem")
        session = tensorquill.init(model, run_id="fr3-two", every=1, sink=second, heartbeat_seconds=0.2)
        try:
            assert _wait(lambda: beatfile.beat_file_path(second.path).exists())
        finally:
            session.close()
            first.close()
    assert beatfile.beat_file_path(second.path).name == f"fr3-two.rank0.{os.getpid()}.beat.json"
    assert not beatfile.beat_file_path(path).exists()


def test_a_beat_that_cannot_be_written_is_said_once_and_training_goes_on(tmp_path, capfd):
    model, opt = _model()
    folder = tmp_path / "out"
    folder.mkdir()
    path = folder / "fr3-fail.rank0.jsonl"
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing of it reaches the training thread as a warning
        written = sink.JsonlSink(path)
        session = tensorquill.init(model, run_id="fr3-fail", every=1, sink=written, heartbeat_seconds=0.05)
        try:
            beat = session._beat_file
            assert _wait(lambda: beat.beats >= 1)
            os.chmod(folder, 0o500)  # no new file in it: every rename fails from here
            try:
                failed = _wait(lambda: beat.failed is not None, 3.0)
                time.sleep(0.2)  # several more failures
                _steps(model, opt, 2)
            finally:
                os.chmod(folder, 0o700)
        finally:
            session.close()
    said = capfd.readouterr().err
    if not failed:
        pytest.skip("this user can write into a folder without write permission")
    assert said.count("the beat file") == 1, said


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no os.fork here")
def test_the_beat_file_does_nothing_in_a_forked_child(tmp_path):
    """A child made by `os.fork` that sets the phase, stops capture and closes the beat file changes nothing:
    the child reports through its exit code (0 when the copy did nothing), and the parent's file is as it was."""
    path = tmp_path / "fr3-fork.rank0.jsonl"
    beat = beatfile.BeatFile(path, run_id="fr3-fork", rank=0, attempt=1, counter=lambda: 0, interval=60.0)
    beat.start()
    try:
        assert _wait(lambda: beat.beats >= 1)
        before = beatfile.beat_file_path(path).read_bytes()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # "multi-threaded, use of fork()": the point here
            pid = os.fork()
        if pid == 0:  # the child: only os._exit leaves it, so nothing of pytest runs here
            code = 1
            try:
                beat.set_phase("eval")
                beat.stop_capture("sink_error", 3)
                beat.close()
                code = 0 if (beat.phase == "train" and beat.capture_stopped is None and not beat._stopping.is_set()) else 2
            finally:
                os._exit(code)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0
        time.sleep(0.3)
        assert beatfile.beat_file_path(path).read_bytes() == before, "the child wrote the parent's beat file"
        assert beat._thread.is_alive() and beat.phase == "train"
    finally:
        beat.close()


# --- Section 9: the end message on the stream --------------------------------------------------------------------


def _metadata_server(fail_first=False):
    """An in-process stand-in for the server that keeps every batch's metadata, by stream, and acknowledges
    it; with `fail_first`, the first stream ends with an error after its first batch of rows."""
    pa = __import__("pyarrow")
    pflight = __import__("pyarrow.flight", fromlist=["flight"])

    class Server(pflight.FlightServerBase):
        def __init__(self):
            super().__init__("grpc://127.0.0.1:0")
            self.streams = []
            self.lock = threading.Lock()

        def do_put(self, context, descriptor, reader, writer):
            with self.lock:
                stream = []
                self.streams.append(stream)
                failing = fail_first and len(self.streams) == 1
            while True:
                try:
                    chunk = reader.read_chunk()
                except StopIteration:
                    return
                metadata = json.loads(chunk.app_metadata.to_pybytes())
                rows = 0 if chunk.data is None else chunk.data.num_rows
                with self.lock:
                    stream.append((metadata, rows))
                if failing and rows:
                    raise pflight.FlightUnavailableError("the stand-in ends this stream")
                # Every row accounted for, as a server of the upload proof answers (close() is True only then, Dec 5).
                writer.write(pa.py_buffer(json.dumps({"store_id": "store-test", "end_byte_offset": metadata["end_byte_offset"], "verdicts": {
                    "stored": rows, "replayed": 0, "conflict": 0, "gap": 0, "late": 0, "unproven": 0,
                    "dropped": 0}}).encode()))

    return Server()


def _streamed(tmp_path, run_id, body, *, fail_first=False, sink_of=None, **options):
    _flight()
    server = _metadata_server(fail_first)
    try:
        model, opt = _model()
        path = tmp_path / f"{run_id}.rank0.jsonl"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            session = tensorquill.init(model, run_id=run_id, every=1,
                                       sink=(sink_of or sink.JsonlSink)(path), heartbeat_seconds=60.0,
                                       endpoint=f"grpc://127.0.0.1:{server.port}", **options)
            body(session, model, opt)
        with server.lock:
            return session, [list(s) for s in server.streams], path
    finally:
        server.shutdown()


def _last_batch(streams):
    assert streams and streams[-1], "the session sent no batch"
    return streams[-1][-1]


def test_a_closed_session_s_stream_ends_with_its_end(tmp_path):
    def body(session, model, opt):
        _steps(model, opt, 3)
        session.close()

    session, streams, _ = _streamed(tmp_path, "fr3-end", body)
    batches = [m for s in streams for m, _ in s]
    assert all(m.get("end_version") == 1 for m in batches), "a batch without end_version: 1"
    metadata, rows = _last_batch(streams)
    assert rows == 0 and metadata["rank_end"] == {"state": "closed", "outcome": "closed"}
    assert sum("rank_end" in m for m in batches) == 1
    sent_rows = [m for m, rows in streams[-1] if rows]
    assert metadata["end_byte_offset"] == sent_rows[-1]["end_byte_offset"]  # after the last rows
    # The end claims no bytes: since the server's second round of the upload proof (Dec 5, 2026) it names its start,
    # equal to its end (until then it named none).
    assert metadata["start_byte_offset"] == metadata["end_byte_offset"] and "manifest" not in metadata


def test_a_session_closed_by_an_exception_says_raised(tmp_path):
    def body(session, model, opt):
        with pytest.raises(KeyError):
            with session:
                _steps(model, opt, 2)
                raise KeyError("in training")

    _, streams, _ = _streamed(tmp_path, "fr3-raised", body)
    assert _last_batch(streams)[0]["rank_end"] == {"state": "closed", "outcome": "raised", "exception": "KeyError"}


def test_a_stopped_session_s_end_says_capture_stopped(tmp_path):
    def body(session, model, opt):
        _stop_by_sink(session, model, opt)
        session.close()

    session, streams, path = _streamed(tmp_path, "fr3-stopend", body, sink_of=lambda p: FailingJsonl(p, good=1))
    end = _last_batch(streams)[0]["rank_end"]
    assert end == {"state": "capture_stopped", "reason": "sink_error", "step": session._stop_step}
    assert sink.read_end_marker(path)["state"] == "capture_stopped"  # the folder says the same


def test_a_writer_stuck_at_close_ends_the_stream_with_close_timeout(tmp_path, monkeypatch):
    release = threading.Event()

    class Stuck(sink.JsonlSink):
        def write(self, records):
            if any(r.get("step", 0) >= 2 for r in records if isinstance(r, dict)):
                release.wait(30)
            super().write(records)

    monkeypatch.setattr(capture, "CLOSE_SECONDS", 1.0)

    def body(session, model, opt):
        _steps(model, opt, 4)
        try:
            session.close()
        finally:
            release.set()
        session._worker.join(10)  # the writer, let go, finishes; the sink close() left open is closed here
        session._sink._sink.close()

    session, streams, path = _streamed(tmp_path, "fr3-stuck", body, sink_of=Stuck)
    assert session._stop_reason == "close_timeout"
    end = _last_batch(streams)[0]["rank_end"]
    assert end["state"] == "capture_stopped" and end["reason"] == "close_timeout"


def test_no_end_on_a_stream_that_fails_mid_run(tmp_path):
    def body(session, model, opt):
        _steps(model, opt, 3)
        assert _wait(lambda: len(session._sink.sender.last_stream_end or {}) > 0 or
                     session._sink.sender.acked_offset > 0)
        session.close()

    _, streams, _ = _streamed(tmp_path, "fr3-midrun", body, fail_first=True)
    assert len(streams) >= 2, "the stand-in did not end the first stream"
    assert not any("rank_end" in m for m, _ in streams[0]), "an end on the stream that failed"
    assert "rank_end" in _last_batch(streams)[0]


def test_send_file_sends_no_end_and_declares_none(tmp_path):
    _flight()
    server = _metadata_server()
    try:
        path = tmp_path / "fr3-file.rank0.jsonl"
        path.write_text("".join(json.dumps({"schema_version": 1, "run_id": "fr3-file", "rank": 0, "attempt": 1,
                                            "step": s}) + "\n" for s in range(3)))
        assert flight.send_file(path, f"grpc://127.0.0.1:{server.port}", "fr3-file", 0, timeout=20)
        batches = [m for s in server.streams for m, _ in s]
    finally:
        server.shutdown()
    assert batches and not any("end_version" in m or "rank_end" in m for m in batches)


def test_the_end_a_session_sets_is_held_and_a_sender_that_sent_nothing_takes_no_end():
    _flight()
    with warnings.catch_warnings():  # a rank over the server's limit: no thread is started, no connection made
        warnings.simplefilter("ignore")
        over = flight.FlightSender("unused.rank100000.jsonl", "grpc://127.0.0.1:9", "fr3-kept", 100_000,
                                   sends_end=True)
    assert over.sends_end and over.rank_end is None
    over.rank_end = {"state": "closed", "outcome": "closed"}
    assert over.rank_end == {"state": "closed", "outcome": "closed"}
    assert over.close(0.1, end={"state": "capture_stopped", "reason": "sink_error", "step": 2}) is False
    assert over.rank_end == {"state": "closed", "outcome": "closed"}  # not sent and not kept: nothing was sent


@pytest.mark.parametrize("resumed", [False, True], ids=["first-stream", "resumed-with-no-new-rows"])
def test_today_s_server_takes_the_end_batch_and_reads_finished(tmp_path, resumed):
    """The binary of this base: an end batch after rows, and (resumed) an end batch on a stream that asked for
    the store and had no new row to send, at the saved offset. Each is acknowledged and the rank reads finished."""
    _flight()
    binary = _built()
    path = tmp_path / "fr3-server.rank0.jsonl"
    path.write_text("".join(json.dumps({"schema_version": 1, "run_id": "fr3-server", "rank": 0, "attempt": 1,
                                        "step": s}) + "\n" for s in range(5)))
    store = tmp_path / "store"
    env = {k: v for k, v in os.environ.items() if k != "TENSORQUILL_TOKEN"}
    process = subprocess.Popen([str(binary), "--listen", "127.0.0.1:0", "--store", str(store), "--watchdog-seconds",
                                "0.5"], stdout=subprocess.PIPE, text=True, env=env)
    try:
        port = int(process.stdout.readline().rsplit(":", 1)[1])  # "tensorquill-server listening on 127.0.0.1:PORT"
        endpoint = f"grpc://127.0.0.1:{port}"
        first = flight.FlightSender(path, endpoint, "fr3-server", 0, sends_end=True)
        assert first.close(20, end={"state": "closed", "outcome": "closed"}), first.last_error
        if resumed:
            again = flight.FlightSender(path, endpoint, "fr3-server", 0, sends_end=True)
            assert again.close(20, end={"state": "closed", "outcome": "closed"}), again.last_error
            assert again.acked_offset == path.stat().st_size and again.replayed is None
        status = next(iter(store.rglob("watchdog.json")), None) if store.exists() else None

        def finished():
            nonlocal status
            status = status or (next(iter(store.rglob("watchdog.json")), None) if store.exists() else None)
            return status is not None and any(
                r.get("state") == "finished" for r in json.loads(status.read_text()).get("ranks", []))

        assert _wait(finished, 30), status.read_text() if status is not None else "no watchdog.json"
    finally:
        process.terminate()
        try:
            process.wait(20)
        except subprocess.TimeoutExpired:
            process.kill()
        process.stdout.close()


# --- Section 9: the atexit close ------------------------------------------------------------------------------


def _script(path, tail, *, run_id="fr3-exit", head=""):
    return (
        "import os, sys, torch, tensorquill\n" + head +
        "model = torch.nn.Linear(4, 4)\n"
        "opt = torch.optim.SGD(model.parameters(), lr=0.1)\n"
        f"session = tensorquill.init(model, run_id={run_id!r}, every=1, sink=tensorquill.JsonlSink({str(path)!r}))\n"
        "for _ in range(2):\n"
        "    opt.zero_grad(); model(torch.ones(2, 4)).sum().backward(); opt.step()\n" + tail
    )


def _run(script, *flags):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "sdk" / "src"), *filter(None, [env.get("PYTHONPATH")])])
    env.pop("TENSORQUILL_ENDPOINT", None)
    return subprocess.run([sys.executable, *flags, "-c", script], env=env, capture_output=True, text=True,
                          timeout=180)


def test_an_uncaught_exception_closes_the_session_as_raised(tmp_path):
    path = tmp_path / "fr3-exit.rank0.jsonl"
    done = _run(_script(path, "raise ValueError('the script fails')\n"))
    assert done.returncode == 1 and "ValueError: the script fails" in done.stderr, done.stderr[-2000:]
    marker = sink.read_end_marker(path)
    assert (marker["state"], marker.get("outcome"), marker.get("exception")) == ("closed", "raised", "ValueError")
    assert beatfile.beat_file_path(path).exists()  # left with its last beat


def test_sys_exit_closes_the_session_as_closed_and_wraps_nothing(tmp_path):
    path = tmp_path / "fr3-exit.rank0.jsonl"
    done = _run(_script(path, "import builtins\n"
                              "assert sys.excepthook is sys.__excepthook__\n"
                              "assert type(sys.exit) is type(builtins.len), sys.exit  # the built-in, not a wrapper\n"
                              "sys.exit(3)\n"))
    assert done.returncode == 3, done.stderr[-2000:]
    marker = sink.read_end_marker(path)
    assert (marker["state"], marker.get("outcome")) == ("closed", "closed")


def test_a_session_closed_by_the_script_is_not_closed_again(tmp_path):
    path = tmp_path / "fr3-exit.rank0.jsonl"
    done = _run(_script(path, "session.close()\n"
                              "before = os.stat(str(tensorquill.sink.end_marker_path(" + repr(str(path)) + "))).st_mtime_ns\n"
                              "print(before)\n"))
    assert done.returncode == 0, done.stderr[-2000:]
    after = sink.end_marker_path(path).stat().st_mtime_ns
    assert int(done.stdout.split()[-1]) == after


def test_a_stopped_session_at_exit_leaves_its_stop_notice(tmp_path):
    path = tmp_path / "fr3-exit.rank0.jsonl"
    head = ("class Failing(tensorquill.JsonlSink):\n"
            "    def write(self, records):\n"
            "        raise OSError('disk gone')\n")
    script = _script(path, "import time\n"
                           "for _ in range(200):\n"
                           "    if session._stopped: break\n"
                           "    opt.zero_grad(); model(torch.ones(2, 4)).sum().backward(); opt.step(); time.sleep(0.01)\n"
                           "assert session._stopped\n", head=head).replace("tensorquill.JsonlSink(", "Failing(")
    done = _run(script, "-W", "error::RuntimeWarning")  # TensorQuill's warnings are RuntimeWarnings
    assert done.returncode == 0, done.stderr[-2000:]
    read = sink.read_end_marker(path)
    assert (read["state"], read["reason"]) == ("capture_stopped", "sink_error")


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no os.fork here")
def test_a_forked_child_closes_nothing_at_its_exit(tmp_path):
    path = tmp_path / "fr3-exit.rank0.jsonl"
    marker = str(sink.end_marker_path(path))
    script = _script(path, "pid = os.fork()\n"
                           "if pid == 0:\n"
                           "    sys.exit(0)\n"
                           "_, status = os.waitpid(pid, 0)\n"
                           f"print('child', os.waitstatus_to_exitcode(status), os.path.exists({marker!r}))\n")
    done = _run(script)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "child 0 False" in done.stdout, done.stdout + done.stderr[-2000:]
    assert sink.read_end_marker(path)["state"] == "closed"  # the parent's own exit closed it


def test_the_exit_close_reads_the_exception_as_the_interpreter_left_it(monkeypatch):
    error = RuntimeError("left")
    monkeypatch.setattr(sys, "last_exc", error, raising=False)
    assert capture._uncaught_exception() is error
    monkeypatch.delattr(sys, "last_exc", raising=False)
    monkeypatch.setattr(sys, "last_value", error, raising=False)
    assert capture._uncaught_exception() is error  # Python 3.10 and 3.11 have no sys.last_exc
    monkeypatch.delattr(sys, "last_value", raising=False)
    assert capture._uncaught_exception() is None


def test_a_streamed_session_closed_at_exit_sends_raised_on_the_stream(tmp_path):
    """The `atexit` close of a streamed session after an uncaught exception: the stream's last batch says
    `raised` with the type, as the end marker does. The stand-in server runs in this process."""
    _flight()
    server = _metadata_server()
    try:
        path = tmp_path / "fr3-exit.rank0.jsonl"
        script = _script(path, "raise ValueError('the script fails')\n").replace(
            "sink=tensorquill.JsonlSink(", f"endpoint='grpc://127.0.0.1:{server.port}', sink=tensorquill.JsonlSink(")
        done = _run(script)
        with server.lock:
            streams = [list(s) for s in server.streams]
    finally:
        server.shutdown()
    assert done.returncode == 1 and "ValueError: the script fails" in done.stderr, done.stderr[-2000:]
    metadata, rows = _last_batch(streams)
    assert rows == 0 and metadata["rank_end"] == {"state": "closed", "outcome": "raised", "exception": "ValueError"}
    marker = sink.read_end_marker(path)
    assert (marker["state"], marker.get("outcome"), marker.get("exception")) == ("closed", "raised", "ValueError")


# --- Section 11: the Python reader of a local file ---------------------------------------------------------------


def _records(path, run_id, steps):
    path.write_text("".join(json.dumps({"schema_version": 1, "run_id": run_id, "rank": 0, "attempt": 1, "step": s})
                            + "\n" for s in steps))


def test_a_local_file_with_a_stop_notice_reads_capture_stopped(tmp_path):
    path = tmp_path / "fr3-ev.rank0.jsonl"
    _records(path, "fr3-ev", range(8))
    assert sink.write_stop_notice(path, run_id="fr3-ev", rank=0, attempt=1, reason="sink_error", step=7)
    found = evidence.build_evidence(path)
    assert found["run_end"]["state"] == "capture_stopped"
    assert (found["run_end"]["reason"], found["run_end"]["step"]) == ("sink_error", 7)
    reasons = {r["code"]: r for r in found["run_state"]["reasons"]}
    assert reasons["capture_stopped"]["state"] == "unknown" and found["run_state"]["state"] != "healthy"
    assert reasons["capture_stopped"]["reasons"] == {"0": "sink_error"}
    assert reasons["capture_stopped"]["steps"] == {"0": 7}
    assert evidence.run_end_line(found).startswith("Run end: capture stopped while training went on (sink_error")


def test_a_run_of_local_files_names_the_rank_whose_capture_stopped(tmp_path):
    """The all-ranks view over local files (`combine_rank_evidence`): rank 1's stop notice is the run's reason."""
    for rank in (0, 1):
        path = tmp_path / f"fr3-two.rank{rank}.jsonl"
        path.write_text("".join(json.dumps({"schema_version": 1, "run_id": "fr3-two", "rank": rank, "attempt": 1,
                                            "step": s}) + "\n" for s in range(8)))
        if rank == 0:
            assert sink.write_end_marker(path, run_id="fr3-two", rank=0, attempt=1)
        else:
            assert sink.write_stop_notice(path, run_id="fr3-two", rank=1, attempt=1, reason="writer_behind", step=5)
    per_rank = {rank: evidence.build_evidence(tmp_path / f"fr3-two.rank{rank}.jsonl") for rank in (0, 1)}
    combined = evidence.combine_rank_evidence(per_rank)
    reasons = {r["code"]: r for r in combined["run_state"]["reasons"]}
    assert reasons["capture_stopped"]["ranks"] == [1] and reasons["capture_stopped"]["steps"] == {"1": 5}


def test_a_local_file_without_a_stop_notice_reads_as_before(tmp_path):
    path = tmp_path / "fr3-ev.rank0.jsonl"
    _records(path, "fr3-ev", range(8))
    assert sink.write_end_marker(path, run_id="fr3-ev", rank=0, attempt=1)
    found = evidence.build_evidence(path)
    assert found["run_end"]["state"] == "closed"
    assert "capture_stopped" not in {r["code"] for r in found["run_state"]["reasons"]}


# --- A closed session is freed; the notice holds once the writer ends; close() keeps its bound -------------------


def _no_collector():
    was = gc.isenabled()
    gc.collect()
    gc.disable()
    return was


def test_a_closed_session_with_a_beat_file_is_freed_without_a_collection(tmp_path):
    """No reference from the beat file's thread or counter to the session outlives `close()`."""
    was = _no_collector()
    try:
        model, opt = _model()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            session = tensorquill.init(model, run_id="fr3-freed", every=1,
                                       sink=sink.JsonlSink(tmp_path / "fr3-freed.rank0.jsonl"), heartbeat_seconds=0.05)
            _steps(model, opt, 3)
            assert _wait(lambda: session._beat_file.beats >= 2)
            session.close()
        gone = weakref.ref(session)
        del session
        assert gone() is None, "the closed session is held until a collection"
    finally:
        if was:
            gc.enable()


class SlowJsonl(sink.JsonlSink):
    """Each write takes `seconds`: a slow disk that works."""

    def __init__(self, path, seconds=0.05):
        super().__init__(path)
        self.seconds = seconds

    def write(self, records):
        time.sleep(self.seconds)
        super().write(records)


def test_a_slow_writer_s_stop_notice_holds_once_the_writer_has_ended(tmp_path, monkeypatch):
    """A writer a full queue behind (`writer_behind`) goes on writing the blocks queued before the stop after
    `close()` has returned. The notice is written by the writer's own last act, after its last write, so the
    file reads `capture_stopped` once the writer has ended (and `not_closed` while it is still writing)."""
    monkeypatch.setattr(capture, "QUEUE_STEPS", 60)  # 60 blocks of one step: about 3 s for the writer to drain
    model, opt = _model()
    path = tmp_path / "fr3-slow.rank0.jsonl"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, run_id="fr3-slow", every=1, sink=SlowJsonl(path), heartbeat_seconds=None)
        deadline = time.monotonic() + DEADLINE
        while not session._stopped and time.monotonic() < deadline:
            _steps(model, opt)
        assert session._stop_reason == "writer_behind"
        started = time.monotonic()
        session.close()
        took = time.monotonic() - started
    assert took < capture.STOPPED_CLOSE_SECONDS + 1.0, took  # close() waits no longer than it did
    assert session._worker.is_alive(), "the writer had already ended: the case is not shown"
    assert sink.read_end_marker(path)["state"] == "not_closed"  # while the writer is still writing
    session._worker.join(DEADLINE)
    assert not session._worker.is_alive()
    session._sink.close()  # close() leaves a sink its writer is still in open, as before: closed here
    read = sink.read_end_marker(path)
    assert (read["state"], read["reason"]) == ("capture_stopped", "writer_behind"), read
    assert json.loads(sink.stop_notice_path(path).read_text())["records_bytes"] == path.stat().st_size


def test_close_keeps_its_bound_when_the_disk_hangs(tmp_path, monkeypatch):
    """A sink, a beat file and a stop notice that all hang: `close()` returns within `CLOSE_SECONDS` (here 1 s),
    as it did before the beat file and the notice; their joins share that budget."""
    hang = threading.Event()

    class Hung(sink.JsonlSink):
        def write(self, records):
            if any(r.get("step", 0) >= 2 for r in records if isinstance(r, dict)):
                hang.wait(60)
            super().write(records)

    real = sink._write_beside
    calls = []

    def hung_rename(path, document, **kwargs):
        calls.append(path.name)
        if len(calls) > 1:
            hang.wait(60)
        return real(path, document, **kwargs)

    monkeypatch.setattr(capture, "CLOSE_SECONDS", 1.0)
    monkeypatch.setattr(sink, "_write_beside", hung_rename)
    monkeypatch.setattr(beatfile, "_write_beside", hung_rename)
    model, opt = _model()
    path = tmp_path / "fr3-hung.rank0.jsonl"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            session = tensorquill.init(model, run_id="fr3-hung", every=1, sink=Hung(path), heartbeat_seconds=0.05)
            assert _wait(lambda: len(calls) >= 2)  # the beat file's second write hangs
            _steps(model, opt, 4)
            started = time.monotonic()
            session.close()
            took = time.monotonic() - started
    finally:
        hang.set()
    assert session._stop_reason == "close_timeout"
    assert took < capture.CLOSE_SECONDS + 0.5, f"close() took {took:.2f} s"
    session._worker.join(10)
    session._sink.close()


def test_a_late_write_lands_nowhere_once_another_session_has_the_file(tmp_path):
    """A beat or a stop notice of an earlier session, written after a session in this process has taken the
    file again, is dropped just before its rename."""
    path = tmp_path / "fr3-late.rank0.jsonl"
    path.write_text("")
    sink.take_turn(path, 1)
    old = beatfile.BeatFile(path, run_id="fr3-late", rank=0, attempt=1, counter=lambda: 0, interval=60.0)
    old._write()
    assert json.loads(beatfile.beat_file_path(path).read_text())["attempt"] == 1
    sink.take_turn(path, 2)  # a new session opens the file
    new = beatfile.BeatFile(path, run_id="fr3-late", rank=0, attempt=2, counter=lambda: 0, interval=60.0)
    new._write()
    old._write()  # late: dropped
    assert json.loads(beatfile.beat_file_path(path).read_text())["attempt"] == 2
    assert not sink.write_stop_notice(path, run_id="fr3-late", rank=0, attempt=1, reason="sink_error", step=None)
    assert not sink.stop_notice_path(path).exists()
    assert not [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")], "a scratch file was left"
    assert sink.write_stop_notice(path, run_id="fr3-late", rank=0, attempt=2, reason="sink_error", step=None)


def test_setting_the_same_phase_writes_nothing_and_changes_are_throttled(tmp_path):
    path = tmp_path / "fr3-throttle.rank0.jsonl"
    beat = beatfile.BeatFile(path, run_id="fr3-throttle", rank=0, attempt=1, counter=lambda: 0, interval=60.0)
    beat.start()
    try:
        assert _wait(lambda: beat.beats >= 1)
        time.sleep(0.3)
        first = beat.beats
        for _ in range(1000):
            beat.set_phase("train")  # the phase it has: nothing to write
        time.sleep(0.4)
        assert beat.beats == first and not beat._changed.is_set()
        started = time.monotonic()
        for i in range(2000):
            beat.set_phase("eval" if i % 2 == 0 else "train")
        beat.set_phase("checkpoint")  # the latest state, written last
        time.sleep(0.8)
        spent = time.monotonic() - started
        written = beat.beats - first
        assert 1 <= written <= spent * (1 / beatfile.MIN_WRITE_GAP_SECONDS) + 2, (written, spent)
        assert json.loads(beatfile.beat_file_path(path).read_text())["phase"] == "checkpoint"
        before = beat.beats
        beat.stop_capture("sink_error", 4)  # a stop is written at once, not after the gap
        assert _wait(lambda: beat.beats > before, beatfile.MIN_WRITE_GAP_SECONDS / 2)
    finally:
        beat.close()


def test_the_stop_warning_says_the_notice(tmp_path):
    model, opt = _model()
    path = tmp_path / "fr3-warn.rank0.jsonl"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session = tensorquill.init(model, run_id="fr3-warn", every=1, sink=FailingJsonl(path, good=1),
                                   heartbeat_seconds=None)
        _stop_by_sink(session, model, opt)
        session.close()
    said = [str(w.message) for w in caught if "stopped capturing" in str(w.message)]
    assert len(said) == 1 and capture.STOP_SAID in said[0], said
    assert "reads as cut off" not in said[0]


# --- The atexit close: its bound, a second Ctrl-C, and child processes ------------------------------------------


def test_a_keyboard_interrupt_ends_the_exit_close(monkeypatch):
    closed = []

    class Fake:
        _closed = False

        def __init__(self, attempt, interrupt):
            self.attempt, self._pid, self.interrupt = attempt, os.getpid(), interrupt

        def close(self, **_):
            closed.append(self.attempt)
            if self.interrupt:
                raise KeyboardInterrupt

    fakes = [Fake(2, True), Fake(1, False)]
    monkeypatch.setattr(capture, "_open_sessions", weakref.WeakSet(fakes))
    with pytest.raises(KeyboardInterrupt):
        capture._close_open_sessions()
    assert closed == [2], "the next session was closed after the interrupt"


def test_the_exit_close_on_a_hung_disk_is_bounded(tmp_path):
    """A script that ends without close() while its sink hangs: the atexit close takes
    `EXIT_CLOSE_SECONDS` at most (timed from inside the child, by an atexit function that runs after it)."""
    path = tmp_path / "fr3-exit.rank0.jsonl"
    head = ("import atexit, threading, time\n"
            "atexit.register(lambda: print('EXIT_CLOSE', time.monotonic() - ended[0], flush=True))\n"
            "ended = [0.0]\n"
            "class Hung(tensorquill.JsonlSink):\n"
            "    def write(self, records):\n"
            "        threading.Event().wait()\n")
    script = _script(path, "ended[0] = time.monotonic()\n", head=head).replace("tensorquill.JsonlSink(", "Hung(")
    script = script.replace("sink=Hung(", "heartbeat_seconds=None, sink=Hung(")
    done = _run(script)
    assert done.returncode == 0, done.stderr[-2000:]
    took = float(done.stdout.split("EXIT_CLOSE")[1].split()[0])
    assert took < capture.EXIT_CLOSE_SECONDS + 1.0, took
    assert sink.read_end_marker(path)["state"] == "not_closed"  # the writer never finished: nothing is claimed


def _spawned_target(path, run_id, fail):
    import torch as _torch

    import tensorquill as _tq

    model = _torch.nn.Linear(4, 4)
    opt = _torch.optim.SGD(model.parameters(), lr=0.1)
    _tq.init(model, run_id=run_id, every=1, sink=_tq.JsonlSink(path), heartbeat_seconds=None)
    for _ in range(2):
        opt.zero_grad()
        model(_torch.ones(2, 4)).sum().backward()
        opt.step()
    if fail:
        raise ValueError("the child fails")


@pytest.mark.parametrize("fail", [False, True], ids=["exits", "raises"])
def test_the_exit_close_in_a_spawned_child(tmp_path, fail):
    """A `multiprocessing` child started by spawn, which ends without close(): its interpreter exits normally
    (`sys.exit` with the target's exit code), so the atexit close runs. multiprocessing catches the target's
    exception and prints it itself, so neither `sys.last_exc` nor `sys.last_value` is set: the raising child
    reads `closed`, outcome `closed`, the limit put to the owner (WAVE_AS_CONTRACT.md section 9, Q3 b)."""
    import multiprocessing

    path = tmp_path / f"fr3-spawn-{int(fail)}.rank0.jsonl"
    context = multiprocessing.get_context("spawn")
    child = context.Process(target=_spawned_target, args=(str(path), path.name.split(".rank")[0], fail))
    child.start()
    child.join(120)
    assert child.exitcode == (1 if fail else 0)
    marker = sink.read_end_marker(path)
    assert (marker["state"], marker.get("outcome")) == ("closed", "closed"), marker


# --- The other readers of a local file: the MCP server and the run listing -------------------------------------


def test_the_mcp_reader_gives_build_evidence_s_run_state_also_after_its_cache(tmp_path):
    from tensorquill import mcp_server

    path = tmp_path / "fr3-mcp.rank0.jsonl"
    _records(path, "fr3-mcp", range(8))
    source = mcp_server.Source(path)
    before = source.capture_evidence(path, 0)  # cached before the notice
    assert before["run_end"]["state"] == "not_closed"
    assert before["run_state"] == evidence.build_evidence(path)["run_state"]
    assert sink.write_stop_notice(path, run_id="fr3-mcp", rank=0, attempt=1, reason="sink_error", step=7)
    after = source.capture_evidence(path, 0)
    assert after["run_end"]["state"] == "capture_stopped"
    assert after["run_state"] == evidence.build_evidence(path)["run_state"]
    assert "capture_stopped" in {r["code"] for r in after["run_state"]["reasons"]}
    fresh = mcp_server.Source(path).capture_evidence(path, 0)  # built with the notice already there
    assert fresh["run_state"] == after["run_state"]


def test_the_run_listing_names_a_rank_whose_capture_stopped(tmp_path):
    from tensorquill import runs

    for rank in (0, 1):
        path = tmp_path / f"fr3-list.rank{rank}.jsonl"
        path.write_text("".join(json.dumps({"schema_version": 1, "run_id": "fr3-list", "rank": rank, "attempt": 1,
                                            "step": s}) + "\n" for s in range(4)))
        if rank == 0:
            assert sink.write_end_marker(path, run_id="fr3-list", rank=0, attempt=1)
        else:
            assert sink.write_stop_notice(path, run_id="fr3-list", rank=1, attempt=1, reason="writer_behind", step=3)
    (row,) = [r for r in runs.list_runs(tmp_path) if r["run_id"] == "fr3-list"]
    end = row["end"]
    assert end["state"] == "not_closed" and end["capture_stopped_ranks"] == [1]
    assert end["capture_stopped"] == {"1": {"reason": "writer_behind", "step": 3}}
    text = runs.listing_text([row], tmp_path)
    assert "capture stopped (rank 1: writer_behind)" in text, text
