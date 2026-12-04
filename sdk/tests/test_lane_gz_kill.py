"""Lane GZ: a gzip records file's writer killed with SIGKILL at 200 random moments, and every reader after it.

A child process writes gzip members through `sink.JsonlSink` (the gzip form, as `init(compress="gzip")`'s sink
does) as fast as it can, and is killed at a random moment; a new child, a new session, then appends to the same
file, so a cut member sits in the middle of it, as after a killed job that was started again. After each kill the
file is checked against an oracle that does not use this package's reader: Python's `zlib` with the gzip
wrapper (`wbits=31`), member after member by its `unused_data`, on the bytes that session wrote.

Read live after each kill (the sender's tail, `flight.read_batch`; the watcher, `evidence._Tail`) and once at the
end (`sink.read_records`, `evidence.read_jsonl`, `build_evidence`), and by the server's folder
reader following the file through all of it: every complete member is read once, in order, each run of cut bytes
is one line left out, nothing raises, and a live reader's offset is at a member's start.

How many kills cut a member is printed. SIGKILL rarely lands inside a write on a local disk (none of 200 did in the
first runs on an M1 Pro, local APFS, Nov 29, 2026; one of 200 did on a Linux CI runner the same day, and its write
had moved the file's time). So the kills are made to cut members, every run: one session in four, chosen at random,
writes a prefix of a member through its sink's own file (as a write the kill stopped after that byte leaves) and
waits there to be killed; and after one kill in seven the parent moves the file's time and adds no byte, as Linux
does for a write the kill stops before its first byte (the time is updated before the copy). The watcher once read
that as a rewrite in place (EV-07) and read the file again from its start: same records, one restart counted (CI
run of Nov 29, 2026). `test_a_member_cut_by_the_writer_s_death_at_each_place` cuts at each place of a member in
turn; the cut at every byte is also tested in `test_lane_gz_records.py` and the shared cases.
"""

from __future__ import annotations

import hashlib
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
    # A member cut by the kill: after `whole` writes, the first `cut` bytes of the next member (`cut` taken modulo
    # its length, never 0; 0 for half of it), written through the sink's own file, and then a wait for the kill.
    # A seventh argument names the run.
    whole, cut = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (None, None)
    rng = random.Random(attempt)
    writer = sink.JsonlSink(path, lock=True)
    print("open", flush=True)
    step = first
    letters = "abcdefghijklmnopqrstuvwxyz0123456789"
    def records(n):
        return [{"schema_version": 1, "run_id": sys.argv[7] if len(sys.argv) > 7 else "kill", "rank": 0,
                 "attempt": attempt, "step": s,
                 "pad": "".join(rng.choice(letters) for _ in range(rng.randint(0, 1500)))}
                for s in range(step, step + n)]
    done = 0
    while True:
        n = rng.randint(1, 20)
        if whole is not None and done == whole:
            import json, time
            text = b"".join(json.dumps(r, separators=(",", ":")).encode() + b"\\n" for r in records(n))
            member = sink.gzip_member(text)
            writer._file.write(member[: len(member) // 2 if cut == 0 else cut % len(member) or 1])
            print("torn", flush=True)
            time.sleep(600)
        writer.write(records(n))
        step += n
        done += 1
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


def _touch(path: Path) -> None:
    """Move `path`'s modification time on by a millisecond and add no byte: what Linux leaves when a write is
    stopped by the writer's death before its first byte (`file_modified` runs before the copy)."""
    found = path.stat()
    os.utime(path, ns=(found.st_atime_ns, found.st_mtime_ns + 1_000_000))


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
    cuts = torn_by_kill = torn_by_tear = touched = 0
    sent_offset, sent_lines = 0, []
    tail = evidence._Tail(path, None)
    try:
        for kill in range(KILLS):
            before = path.stat().st_size if path.exists() else 0
            tear = rng.random() < 0.25
            argv = [sys.executable, "-S", "-c", CHILD, str(SRC), str(path), str(kill * 1_000_000), str(kill + 1)]
            if tear:
                argv += [str(rng.randint(0, 3)), str(rng.randint(1, 1 << 20))]
            child = subprocess.Popen(argv, stdout=subprocess.PIPE, text=True)
            assert child.stdout.readline().strip() == "open"
            if tear:
                assert child.stdout.readline().strip() == "torn"
                torn_by_tear += 1
            else:
                time.sleep(rng.uniform(0.0, 0.03))
            child.send_signal(signal.SIGKILL)
            child.wait(30)
            child.stdout.close()
            killed_at = path.stat().st_size
            if not tear and _oracle(path.read_bytes()[before:killed_at])[1]:
                torn_by_kill += 1  # the kill itself landed inside a write and left part of a member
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
            if kill % 7 == 3:
                # A session whose kill stopped its first write before its first byte: the time moves, nothing is
                # added, between two looks of the watcher.
                _touch(path)
                touched += 1
                tail.poll()
                assert flight.read_batch(path, sent_offset, 50, 1 << 20)[1] == sent_offset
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
    print(f"{KILLS} kills: {torn_by_tear} in the middle of a member's write, {torn_by_kill} more inside a write by "
          f"chance, {touched} times moved with no byte added; "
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
        pytest.importorskip("pyarrow.parquet", reason="pyarrow is not installed")
        import pyarrow.parquet as pq

        stored = sorted(row["step"] for part in (store / "runs" / "kill").rglob("part-*.parquet")
                        for row in pq.read_table(part, partitioning=None).select(["step"]).to_pylist())
        assert stored == steps


# Where a member is cut, by the first bytes written of it: in its 20-byte header (inside the magic, the flags, the
# extra field's length, its TQ length), at the start of its deflate data, in the middle, and in its 8-byte trailer
# (the CRC, the length). Negative: from the member's end.
CUT_PLACES = (1, 2, 3, 4, 9, 10, 12, 15, 16, 18, 19, 20, 21, 0, -8, -6, -4, -1)


def _session(path: Path, first: int, attempt: int, whole: int, cut: int, run_id: str) -> None:
    """One session that writes `whole` blocks, then the first `cut` bytes of the next member, and is killed there."""
    child = subprocess.Popen([sys.executable, "-S", "-c", CHILD, str(SRC), str(path), str(first), str(attempt),
                              str(whole), str(cut), run_id], stdout=subprocess.PIPE, text=True)
    assert child.stdout.readline().strip() == "open"
    assert child.stdout.readline().strip() == "torn"
    child.send_signal(signal.SIGKILL)
    child.wait(30)
    child.stdout.close()


@pytest.mark.filterwarnings("error::ResourceWarning")
@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
def test_a_member_cut_by_the_writer_s_death_at_each_place(tmp_path):
    """For each place of a member in `CUT_PLACES`: a session writes none or two blocks, then that much of the next
    member, and is killed there; the watcher and the sender look; the file's time moves with no byte added (a
    write the next kill stopped before its first byte) and they look again; a new session writes two blocks, then
    cuts its next member at the same place, and is killed. The file stays inside the identity windows (its first
    4 KiB and 64 KiB) in the cases with no block first. Every live reader reads every complete member once, passes
    the cut member over as one line, waits at the last cut, and never takes the file for a rewritten one; the
    server's folder reader, following all of them, does the same."""
    records = tmp_path / "records"
    records.mkdir()
    binary = _server()
    server, said, said_file = None, tmp_path / "server.log", None
    if binary is not None:
        home = tmp_path / "home"
        for name in ("state", "cache", "tmp"):
            (home / name).mkdir(parents=True)
        env = dict(os.environ, XDG_STATE_HOME=str(home / "state"), XDG_CACHE_HOME=str(home / "cache"),
                   TMPDIR=str(home / "tmp"))
        said_file = said.open("w")  # closed with the server: left to the collector, it is a ResourceWarning
        server = subprocess.Popen([str(binary), "--records", str(records), "--store", str(tmp_path / "store"),
                                   "--flush-seconds", "0.2", "--watchdog-seconds", "0.5"],
                                  stdout=subprocess.DEVNULL, stderr=said_file, env=env)
    ends = {}
    try:
        for index, cut in enumerate(CUT_PLACES):
            run_id = f"cut{index}"
            path = records / f"{run_id}.rank0.jsonl.gz"
            tail, offset, lines = evidence._Tail(path, None), 0, []

            def look() -> None:
                nonlocal offset
                while True:
                    found, end, _ = flight.read_batch(path, offset, 50, 1 << 20)
                    if end == offset:
                        break
                    lines.extend(found)
                    offset = end
                tail.poll()

            whole = 2 * (index % 2)
            _session(path, 0, 1, whole, cut, run_id)
            first = path.stat().st_size
            look()
            # The sender's saved offset is bound to the bytes before it (`flight.file_identity`): they never change.
            held, identity = offset, flight.file_identity(path, offset)
            _touch(path)
            look()
            _session(path, 1_000_000, 2, 2, cut, run_id)
            look()
            assert flight.file_identity(path, held) == identity, cut
            texts_one, cut_one = _oracle(path.read_bytes()[:first])
            texts_two, cut_two = _oracle(path.read_bytes()[first:])
            assert cut_one and cut_two, cut
            want = [line for text in texts_one for line in text.splitlines(keepends=True)] + [sink.CUT_LINE] + [
                line for text in texts_two for line in text.splitlines(keepends=True)]
            assert [line + b"\n" for line in lines] == want, cut
            assert tail.restarts == 0, cut
            assert tail.left_out == 1, cut
            assert tail._digest.digest() == hashlib.sha256(path.read_bytes()[: tail._offset]).digest(), cut
            steps = [json.loads(line)["step"] for line in want if line != sink.CUT_LINE]
            assert [r["step"] for r in tail.records] == steps, cut
            data, cuts = sink.read_records(path)
            assert data.splitlines(keepends=True) == [*want, sink.CUT_LINE] and cuts == 2, cut
            ends[path.name] = (offset, steps)
        if server is not None:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                saved = {}
                for name in ends:
                    try:
                        saved[name] = json.loads((tmp_path / "store" / "folder" / f"{name}.json").read_text())
                    except (OSError, ValueError):
                        pass
                if all(saved.get(name, {}).get("offset") == end for name, (end, _) in ends.items()):
                    break
                time.sleep(0.3)
            for name, (end, _) in ends.items():
                assert saved[name]["offset"] == end and saved[name]["lines_skipped"] == 1, (name, saved.get(name))
    finally:
        if server is not None:
            server.terminate()
            server.wait(30)
            said_file.close()
    if server is not None:
        text = said.read_text()
        assert "read again from its start" not in text, text[-2000:]
