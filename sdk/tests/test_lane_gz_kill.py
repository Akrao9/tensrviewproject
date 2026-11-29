"""Lane GZ: a gzip records file's writer killed with SIGKILL at 200 random moments, and every reader after it.

A child process writes gzip members through `sink.JsonlSink` (the gzip form, as `init(compress="gzip")`'s sink
does) as fast as it can, and is killed at a random moment; a new child, a new session, then appends to the same
file, so a cut member sits in the middle of it, as after a killed job that was started again. After each kill the
file is checked against an oracle that does not use this package's reader: Python's `zlib` with the gzip
wrapper (`wbits=31`), member after member by its `unused_data`, on the bytes that session wrote.

Read live after each kill (the sender's tail, `flight.read_batch`; the watcher, `evidence._Tail`) and once at the
end (`sink.read_records`, `evidence.read_jsonl`, `build_evidence` by both engines), and by the server's folder
reader following the file through all of it: every complete member is read once, in order, each run of cut bytes
is one line left out, nothing raises, and a live reader's offset is at a member's start.

How many kills left a cut member is printed: SIGKILL rarely lands inside a write on a local disk (none of 200 did
in the first runs here, Nov 29, 2026, M1 Pro, local APFS). So after one kill in four, chosen at random, the parent
appends what a write torn at a random byte leaves (a random prefix of a member), as such a kill would have, before
the next session starts; the cut itself at every byte is also tested in `test_lane_gz_records.py` and the shared
cases.
"""

from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import sys
import textwrap
import time
import zlib
from pathlib import Path

import pytest

import conftest
from tensorquill import evidence, flight, sink

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
KILLS = 200

CHILD = textwrap.dedent("""
    import os, random, sys, types
    package = types.ModuleType("tensorquill")
    package.__path__ = [os.path.join(sys.argv[1], "tensorquill")]
    sys.modules["tensorquill"] = package  # sink and manifest alone: no torch, so a child starts in milliseconds
    from tensorquill import sink
    path, first, attempt = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    rng = random.Random(attempt)
    writer = sink.JsonlSink(path, lock=True)
    print("open", flush=True)
    step = first
    letters = "abcdefghijklmnopqrstuvwxyz0123456789"
    while True:
        n = rng.randint(1, 20)
        writer.write([{"schema_version": 1, "run_id": "kill", "rank": 0, "attempt": attempt, "step": s,
                       "pad": "".join(rng.choice(letters) for _ in range(rng.randint(0, 1500)))}
                      for s in range(step, step + n)])
        step += n
""")


def _oracle(data: bytes) -> tuple[list[bytes], bool]:
    """The texts of the complete members of `data` (one session's bytes), read by zlib alone, and whether bytes are
    left after them (a cut member)."""
    texts, rest = [], data
    while rest:
        inflater = zlib.decompressobj(wbits=31)
        try:
            text = inflater.decompress(rest)
        except zlib.error:
            return texts, True
        if not inflater.eof:
            return texts, True
        texts.append(text)
        rest = inflater.unused_data
    return texts, False


def _server():
    named = os.environ.get(conftest.SERVER_BIN_ENV)
    found = Path(named) if named else conftest.built_server_binary()
    return found if found is not None and found.is_file() else None


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no os.fork here")
def test_two_hundred_kills_while_members_are_written(tmp_path):
    rng = random.Random(20261129)
    records = tmp_path / "records"
    records.mkdir()
    path = records / "kill.rank0.jsonl.gz"
    binary = _server()
    server = None
    store = tmp_path / "store"
    if binary is not None:
        home = tmp_path / "home"
        for name in ("state", "cache", "tmp"):
            (home / name).mkdir(parents=True)
        env = dict(os.environ, XDG_STATE_HOME=str(home / "state"), XDG_CACHE_HOME=str(home / "cache"),
                   TMPDIR=str(home / "tmp"))
        server = subprocess.Popen([str(binary), "--records", str(records), "--store", str(store),
                                   "--flush-seconds", "0.2", "--watchdog-seconds", "0.5"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    events: list[object] = []  # each complete member's text, and "cut" for a cut one, in file order
    cuts = torn_by_kill = appended = 0
    sent_offset, sent_lines = 0, []
    tail = evidence._Tail(path, None)
    try:
        for kill in range(KILLS):
            before = path.stat().st_size if path.exists() else 0
            child = subprocess.Popen([sys.executable, "-S", "-c", CHILD, str(SRC), str(path), str(kill * 1_000_000),
                                      str(kill + 1)], stdout=subprocess.PIPE, text=True)
            assert child.stdout.readline().strip() == "open"
            time.sleep(rng.uniform(0.0, 0.03))
            child.send_signal(signal.SIGKILL)
            child.wait(30)
            child.stdout.close()
            killed_at = path.stat().st_size
            if _oracle(path.read_bytes()[before:killed_at])[1]:
                torn_by_kill += 1  # the kill itself left part of a member
            if rng.random() < 0.25:  # what a write torn by the kill leaves: part of a member
                appended += 1
                torn = sink.gzip_member(b"".join(json.dumps({"schema_version": 1, "run_id": "kill", "rank": 0,
                                                             "attempt": kill + 1, "step": -1 - s}).encode() + b"\n"
                                                 for s in range(rng.randint(1, 30))))
                with path.open("ab") as file:
                    file.write(torn[: rng.randint(1, len(torn) - 1)])
            after = path.stat().st_size
            texts, cut = _oracle(path.read_bytes()[before:after])
            events.extend(texts)
            if cut:
                cuts += 1
                events.append("cut")
            # Live readers, after each kill: what they read must be the complete members so far.
            while True:
                lines, end, _ = flight.read_batch(path, sent_offset, 50, 1 << 20)
                if end == sent_offset:
                    break
                sent_lines.extend(lines)
                sent_offset = end
            tail.poll()
    except BaseException:
        if server is not None:
            server.kill()
            server.wait(30)
        raise
    # The oracle's file: complete members' lines, one cut line for each run of cut members with a member after it,
    # and, for a reader of the whole file, one for the cut at the end.
    whole: list[bytes] = []
    live: list[bytes] = []
    for index, event in enumerate(events):
        if event == "cut":
            if whole and whole[-1] == sink.CUT_LINE:
                continue
            whole.append(sink.CUT_LINE)
        else:
            whole.extend(event.splitlines(keepends=True))
    trailing = bool(events) and events[-1] == "cut"
    live = whole[:-1] if trailing else list(whole)
    passed_over = live.count(sink.CUT_LINE)
    steps = [json.loads(line)["step"] for line in whole if line != sink.CUT_LINE]
    print(f"{KILLS} kills: {torn_by_kill} cut a member themselves, {appended} torn writes appended after a kill; "
          f"{cuts} sessions end in a cut member ({passed_over} runs of cut bytes passed over, "
          f"{'one' if trailing else 'none'} at the end); {len(steps)} steps in complete members; "
          f"file {path.stat().st_size:,} bytes")
    assert len(steps) == len(set(steps)) and steps == sorted(steps)
    # Readers of the whole file.
    data, cut_count = sink.read_records(path)
    assert data.splitlines(keepends=True) == whole
    assert cut_count == whole.count(sink.CUT_LINE)
    read, left_out = evidence.read_jsonl(path)
    assert [r["step"] for r in read] == steps and left_out == whole.count(sink.CUT_LINE)
    assert evidence.build_evidence(path).get("lines_left_out", 0) == left_out
    if binary is not None:
        rust = evidence.build_evidence(path, detectors="rust", server_binary=binary)
        assert rust.get("lines_left_out", 0) == left_out
    # The live readers: every complete member, each passed-over cut counted, none waited past.
    assert [line + b"\n" for line in sent_lines] == live
    assert [r["step"] for r in tail.records] == steps and tail.left_out == passed_over
    assert tail.restarts == 0
    # The server's folder reader, which followed the file through every kill.
    if server is not None:
        try:
            deadline = time.monotonic() + 120
            saved = store / "folder" / f"{path.name}.json"
            while time.monotonic() < deadline:
                try:
                    offset = json.loads(saved.read_text())
                except (OSError, ValueError):
                    offset = {}
                if offset.get("offset") == sent_offset:
                    break
                time.sleep(0.3)
            assert offset.get("offset") == sent_offset, offset
            assert offset["lines_skipped"] == passed_over
        finally:
            server.terminate()
            server.wait(30)
        pytest.importorskip("pyarrow.parquet", reason="the flight extra is not installed")
        import pyarrow.parquet as pq

        stored = sorted(row["step"] for part in (store / "runs" / "kill").rglob("part-*.parquet")
                        for row in pq.read_table(part, partitioning=None).select(["step"]).to_pylist())
        assert stored == steps
