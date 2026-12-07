"""Lane GZ: the records file in gzip members (the owner's decision of Nov 28, 2026).

- The form: `<run_id>.rank<N>.jsonl.gz`, gzip members joined end to end, one for each `write` of the sink (each
  batch the writer thread flushes), each holding the same JSON lines; an ordinary `.gz` (`gzip.decompress` reads
  it). `init(compress="gzip")` or `TENSORQUILL_COMPRESS=gzip` asks for it; the plain `.jsonl` stays the default.
- The one reading rule (`sink.read_members`), held to the shared cases the server's folder reader is held to
  (`fixtures/gz_members/cases.json`): a member being written is waited on, a cut one a later member follows is
  one line that is not JSON (`sink.CUT_LINE`), counted where a torn line is.
- Every reader takes both forms, the side files keep the stem `<run_id>.rank<N>`, and a rank with both forms
  in one folder is read from the plain file and said, never merged.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import beatfile, compare, evidence, flight, manifest, mcp_server, runs, sink
from tensorquill import evidence_records

HERE = Path(__file__).resolve().parent
CASES = json.loads((HERE / "fixtures" / "gz_members" / "cases.json").read_text())
sys.path.insert(0, str(HERE))
import record_generator  # noqa: E402


def _case(name: str) -> dict:
    return next(case for case in CASES["cases"] if case["name"] == name)


def _read(data: bytes, final: bool, most: int = sink.MEMBER_MOST_BYTES) -> sink.MembersRead:
    return sink.read_members(io.BytesIO(data), 0, len(data), final=final, most=most)


# --- The reading rule -------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", [case["name"] for case in CASES["cases"]])
def test_each_shared_case_reads_as_written_down(name):
    case = _case(name)
    data = base64.b64decode(case["bytes"])
    for mode, final in (("live", False), ("whole", True)):
        got = _read(data, final, case["most"])
        want = case[mode]
        assert (got.end, got.cut, got.members, got.waiting) == (want["end"], want["cut"], want["members"],
                                                                 want["waiting"]), (name, mode)
        assert got.data == base64.b64decode(want["text"]), (name, mode)


def test_the_named_cases_hold_what_their_names_say():
    three = base64.b64decode(_case("three_members")["bytes"])
    assert _read(three, False).data == gzip.decompress(three)  # an ordinary .gz, read whole by Python's gzip
    cut = base64.b64decode(_case("last_cut_at_75")["bytes"])
    live, whole = _read(cut, False), _read(cut, True)
    assert live.waiting and live.cut == 0 and live.members == 2
    assert whole.cut == 1 and whole.data.endswith(sink.CUT_LINE) and whole.end == len(cut)
    after = _read(base64.b64decode(_case("cut_then_member_10")["bytes"]), False)
    assert after.cut == 1 and not after.waiting and after.data.count(sink.CUT_LINE) == 1
    assert _read(base64.b64decode(_case("python_gzip_module")["bytes"]), False).members == 2
    assert _read(base64.b64decode(_case("no_newline_member")["bytes"]), False).data.count(b"\n") == 2
    with pytest.raises(EOFError):  # Python's gzip refuses a cut file, which is why every reader goes by members
        gzip.decompress(cut)


def test_every_cut_of_a_member_waits_live_and_is_one_cut_line_once_a_member_follows():
    one = sink.gzip_member(b"".join(record_generator.line({"run_id": "r", "rank": 0, "attempt": 1, "step": s}).encode()
                                    + b"\n" for s in range(9)))
    for at in range(1, len(one)):
        live = _read(one[:at], False)
        assert live.waiting and live.end == 0 and live.members == 0, at
        joined = _read(one[:at] + one, False)
        assert (joined.cut, joined.members, joined.end) == (1, 1, at + len(one)), at
        assert joined.data.startswith(sink.CUT_LINE)


def test_a_member_over_the_bound_is_read_no_further_than_it():
    big = sink.gzip_member(b"x" * 5000 + b"\n")
    got = _read(big + sink.gzip_member(b"{}\n"), False, most=1000)
    assert got.cut == 1 and got.data == sink.CUT_LINE + b"{}\n"


# --- The writer -------------------------------------------------------------------------------------------


def _records(n: int, run_id: str = "gzw", start: int = 0) -> list[dict]:
    return [{"schema_version": 1, "run_id": run_id, "rank": 0, "attempt": 1, "step": step, "ts": 1.5,
             "grad_norm": step / 7, "loss": float("nan") if step == 3 else 0.5} for step in range(start, start + n)]


def test_the_sink_writes_one_member_a_write_and_the_same_lines_as_the_plain_form(tmp_path):
    plain, gz = sink.JsonlSink(tmp_path / "a.rank0.jsonl"), sink.JsonlSink(tmp_path / "a.rank0.jsonl.gz")
    assert (plain.compress, gz.compress) == (None, "gzip")
    for block in (_records(49), _records(1, start=49), _records(7, start=50)):
        plain.write(block)
        gz.write(block)
    plain.close()
    gz.close()
    data = (tmp_path / "a.rank0.jsonl.gz").read_bytes()
    assert gzip.decompress(data) == (tmp_path / "a.rank0.jsonl").read_bytes()
    assert _read(data, False).members == 3


def test_a_write_past_the_member_size_is_split_at_line_ends(tmp_path, monkeypatch):
    monkeypatch.setattr(sink, "MEMBER_WRITE_BYTES", 500)
    path = tmp_path / "s.rank0.jsonl.gz"
    written = sink.JsonlSink(path)
    written.write(_records(40))
    written.close()
    got = _read(path.read_bytes(), False)
    assert got.members > 1 and got.cut == 0
    assert [json.loads(line)["step"] for line in got.data.splitlines()] == list(range(40))


# --- Names: one stem for both forms -----------------------------------------------------------------------


def test_the_files_beside_keep_the_stem_in_both_forms(tmp_path):
    for name in ("run.a.rank3.jsonl", "run.a.rank3.jsonl.gz"):
        path = tmp_path / name
        assert sink.records_stem(path) == "run.a.rank3"
        assert sink.end_marker_path(path).name == "run.a.rank3.end.json"
        assert sink.stop_notice_path(path).name == "run.a.rank3.stop.json"
        assert beatfile.beat_file_path(path).name == "run.a.rank3.beat.json"
        assert flight.offset_path(path).name == "run.a.rank3.offset"
        assert manifest.rank_settings_path(path, "run.a", 3).name == "run.a.rank3.settings.json"
        assert manifest.run_id_of_file(path) == "run.a"
        assert sink.records_file_parts(path) == ("run.a", 3, None)
        assert evidence.default_evidence_path(path, []).name == "run.a.rank3.evidence.json"
    assert sink.records_file_parts("x.rank0.77.jsonl.gz") == ("x", 0, 77)
    assert sink.records_file_name("x", 2, compress="gzip") == "x.rank2.jsonl.gz"
    assert flight.offset_path("other.json").name == "other.offset"


# --- Every reader takes both forms ------------------------------------------------------------------------


def _both(tmp_path: Path, text: bytes, members: int = 4, seed: int = 0) -> tuple[Path, Path]:
    """`text` as a plain file and as gzip members cut at random line ends, in two folders."""
    rng = random.Random(seed)
    (tmp_path / "plain").mkdir(exist_ok=True)
    (tmp_path / "gz").mkdir(exist_ok=True)
    name = "run.rank0"
    plain, gz = tmp_path / "plain" / f"{name}.jsonl", tmp_path / "gz" / f"{name}.jsonl.gz"
    plain.write_bytes(text)
    lines = text.splitlines(keepends=True)
    cuts = sorted(rng.sample(range(1, max(len(lines), 2)), min(members - 1, max(len(lines) - 1, 0))))
    pieces = [b"".join(lines[a:b]) for a, b in zip([0, *cuts], [*cuts, len(lines)])]
    gz.write_bytes(b"".join(sink.gzip_member(piece) for piece in pieces if piece))
    return plain, gz


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_the_evidence_of_a_gzip_file_is_the_plain_file_s(tmp_path, seed):
    case = record_generator.generate(seed)
    text = next(iter(case.files().values())).encode()
    plain, gz = _both(tmp_path, text, members=5, seed=seed)
    assert evidence.read_jsonl(plain) == evidence.read_jsonl(gz)
    assert evidence.load_records(plain, all_attempts=True) == evidence.load_records(gz, all_attempts=True)
    one, two = evidence.build_evidence(plain), evidence.build_evidence(gz)
    for kept in (one, two):
        kept.pop("run", None)
        kept.pop("source", None)
    assert json.dumps(one, sort_keys=True, default=str) == json.dumps(two, sort_keys=True, default=str)


def test_a_cut_member_is_one_line_left_out_for_every_whole_file_reader(tmp_path):
    first = sink.gzip_member(b"".join(json.dumps(r).encode() + b"\n" for r in _records(5)))
    second = sink.gzip_member(b"".join(json.dumps(r).encode() + b"\n" for r in _records(5, start=5)))
    path = tmp_path / "gzw.rank0.jsonl.gz"
    path.write_bytes(first + second[: len(second) // 2] + second)
    records, left_out = evidence.read_jsonl(path)
    assert [r["step"] for r in records] == list(range(10)) and left_out == 1
    # As read_jsonl reads it, the cut member left out (it raised ValueError until Dec 2, 2026).
    assert [r["step"] for r in evidence.load_records(path)] == list(range(10))
    assert evidence.build_evidence(path)["lines_left_out"] == 1
    found, skipped = mcp_server._complete_lines(path)
    assert len(found) == 10 and skipped == 1
    assert [r["step"] for r in compare._whole_lines(path, 0)] == list(range(10))
    assert [record["step"] for _, record in runs._file_lines(path)] == list(range(10))


def test_the_watcher_reads_a_member_once_it_is_complete(tmp_path):
    path = tmp_path / "gzw.rank0.jsonl.gz"
    member = sink.gzip_member(b"".join(json.dumps(r).encode() + b"\n" for r in _records(4)))
    path.write_bytes(member[:10])
    tail = evidence._Tail(path, None)
    assert not tail.poll() and tail.records == []
    with path.open("ab") as file:
        file.write(member[10:])
    assert tail.poll() and [r["step"] for r in tail.records] == [0, 1, 2, 3]
    with path.open("ab") as file:
        file.write(sink.gzip_member(b"".join(json.dumps(r).encode() + b"\n" for r in _records(2, start=4))))
    assert tail.poll() and [r["step"] for r in tail.records] == [0, 1, 2, 3, 4, 5]
    assert tail.restarts == 0


def test_a_rewrite_in_place_right_after_the_watcher_decodes_is_caught_at_its_next_look(tmp_path, monkeypatch):
    """The review's scenario (round 4): the file is rewritten in place, same length, between the watcher's decoding
    of new members and anything it does after. The watcher hashes exactly the bytes it decoded, so its next look
    (the time moved, the file did not grow) finds the bytes changed and reads the file again. Before, the bytes were
    read a second time for the hash, which then held the new bytes beside records of the old ones, and no later look
    restarted."""
    def text(value: str) -> bytes:
        return b"".join(json.dumps({"schema_version": 1, "run_id": "rw", "rank": 0, "attempt": 1, "step": step,
                                    "loss": value}).encode() + b"\n" for step in range(3))

    path = tmp_path / "rw.rank0.jsonl.gz"
    path.write_bytes(sink.gzip_member(text("0.1"), level=0))  # stored blocks: the same length for the same text length
    rewrite = sink.gzip_member(text("0.2"), level=0)
    assert len(rewrite) == path.stat().st_size
    decode = evidence.read_members
    calls = []

    def decode_then_rewrite(*args, **kwargs):
        got = decode(*args, **kwargs)
        if not calls:
            calls.append(1)
            before = path.stat()
            with path.open("r+b") as file:
                file.write(rewrite)
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000))
        return got

    for module in (evidence, evidence_records): monkeypatch.setattr(module, "read_members", decode_then_rewrite)
    tail = evidence._Tail(path, None)
    tail.poll()
    assert [r["loss"] for r in tail.records] == ["0.1"] * 3 and tail.restarts == 0
    tail.poll()
    assert tail.restarts == 1 and [r["loss"] for r in tail.records] == ["0.2"] * 3


def test_the_watcher_reads_members_longer_than_its_chunk_and_moves_only_past_what_it_hashed(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence._Tail, "GZIP_CHUNK", 64)
    path = tmp_path / "gzw.rank0.jsonl.gz"
    members = [sink.gzip_member(b"".join(json.dumps(r).encode() + b"\n" for r in _records(n, start=s)))
               for s, n in ((0, 5), (5, 1), (6, 7))]
    path.write_bytes(members[0] + members[1][:9] + members[1] + members[2] + members[2][:30])
    tail = evidence._Tail(path, None)
    tail.poll()
    assert [r["step"] for r in tail.records] == list(range(13)) and tail.left_out == 1
    assert tail._offset == len(members[0]) + 9 + len(members[1]) + len(members[2])
    assert tail._digest.digest() == hashlib.sha256(path.read_bytes()[: tail._offset]).digest()
    with path.open("ab") as file:
        file.write(members[2][30:])
    assert tail.poll() and [r["step"] for r in tail.records][-7:] == list(range(6, 13)) and tail.restarts == 0
    assert tail._offset == path.stat().st_size
    assert tail._digest.digest() == hashlib.sha256(path.read_bytes()).digest()


class _CountingPath(type(Path())):
    """A path whose files count the bytes read through them (`read` only), in `READ`."""

    READ: list = [0]
    LARGEST: list = [0]  # the most bytes one read gave

    def open(self, *args, **kwargs):  # type: ignore[override]
        opened = super().open(*args, **kwargs)
        count = self.READ

        class Counted:
            def __init__(self, inner):
                self.inner = inner

            def read(self, *a):
                data = self.inner.read(*a)
                count[0] += len(data)
                _CountingPath.LARGEST[0] = max(_CountingPath.LARGEST[0], len(data))
                return data

            def __getattr__(self, name):
                return getattr(self.inner, name)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.inner.close()

        return Counted(opened)


def test_a_cut_tail_longer_than_several_chunks_is_read_once_and_then_not_until_the_file_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence._Tail, "GZIP_CHUNK", 4096)
    whole = sink.gzip_member(b"".join(json.dumps(r).encode() + b"\n" for r in _records(3)))
    big = sink.gzip_member(b"".join(json.dumps({**r, "pad": os.urandom(600).hex()}).encode() + b"\n"
                                    for r in _records(60, start=3)), level=1)
    assert len(big) > 10 * 4096
    path = _CountingPath(tmp_path / "gzc.rank0.jsonl.gz")
    path.write_bytes(whole + big[: len(big) - 10])  # a cut tail many chunks long, no session after it
    tail = evidence._Tail(path, None)
    tail.poll()
    assert [r["step"] for r in tail.records] == [0, 1, 2] and tail._offset == len(whole)
    for _ in range(3):  # nothing changed: nothing of the tail is read again
        _CountingPath.READ[0] = 0
        tail.poll()
        assert _CountingPath.READ[0] <= 2 * evidence._Tail.CHECKED_BYTES, _CountingPath.READ[0]
    assert tail._digest.digest() == hashlib.sha256(whole).digest()
    # A new session's member after the cut tail: the cut is passed over once, the member read, nothing again.
    with path.open("ab") as file:
        file.write(whole)
    tail.poll()
    assert [r["step"] for r in tail.records] == [0, 1, 2, 0, 1, 2] and tail.left_out == 1 and tail.restarts == 0
    assert tail._offset == path.stat().st_size
    assert tail._digest.digest() == hashlib.sha256(path.read_bytes()).digest()


def _member_of_size(size: int, start: int = 100) -> bytes:
    """A member of stored blocks (level 0) of exactly `size` bytes, its one record's padding tuned to it."""
    for pad in range(0, 4000):
        member = sink.gzip_member(json.dumps({"schema_version": 1, "run_id": "gzw", "rank": 0, "attempt": 1,
                                              "step": start, "pad": "x" * pad}).encode() + b"\n", level=0)
        if len(member) == size:
            return member
    raise AssertionError(f"no member of {size} bytes")


def _keep_time(path: Path, found: os.stat_result) -> None:
    os.utime(path, ns=(found.st_atime_ns, found.st_mtime_ns))


def test_a_cut_member_alone_replaced_by_another_file_of_its_size_and_time_is_read(tmp_path):
    """The review of round 5 (its case s2): with nothing complete read yet (offset 0), the file is replaced by another
    of the same size and modification time (as `cp -p`, `rsync -t` or `tar` leave one). The look that found nothing
    complete keeps the file's device and inode too, so the new file is read at the next look."""
    cut = sink.gzip_member(b"".join(json.dumps(r).encode() + b"\n" for r in _records(5)), level=0)[:-20]
    path = tmp_path / "gzw.rank0.jsonl.gz"
    path.write_bytes(cut)
    tail = evidence._Tail(path, None)
    tail.poll()
    tail.poll()
    assert tail.records == []
    found = path.stat()
    other = tmp_path / "other.rank0.jsonl.gz"
    other.write_bytes(_member_of_size(len(cut)))
    _keep_time(other, found)
    os.replace(other, path)
    assert (path.stat().st_size, path.stat().st_mtime_ns) == (found.st_size, found.st_mtime_ns)
    tail.poll()
    assert [r["step"] for r in tail.records] == [100]


def test_a_cut_tail_rewritten_in_place_to_whole_members_of_its_size_and_time_is_read(tmp_path):
    """The review of round 5 (its case s1): a cut tail rewritten in place, same size, the modification time set back.
    The change time moves with the rewrite (`os.utime` cannot set it back) and is part of what the look that found
    nothing complete keeps, so the members are read at the next look; no restart, since the bytes read did not
    change."""
    first = sink.gzip_member(b"".join(json.dumps(r).encode() + b"\n" for r in _records(3)))
    cut = sink.gzip_member(b"".join(json.dumps(r).encode() + b"\n" for r in _records(5, start=3)), level=0)[:-20]
    path = tmp_path / "gzw.rank0.jsonl.gz"
    path.write_bytes(first + cut)
    tail = evidence._Tail(path, None)
    tail.poll()
    tail.poll()
    assert [r["step"] for r in tail.records] == [0, 1, 2]
    found = path.stat()
    time.sleep(0.01)
    with path.open("r+b") as file:
        file.seek(len(first))
        file.write(_member_of_size(len(cut)))
    _keep_time(path, found)
    assert (path.stat().st_size, path.stat().st_mtime_ns) == (found.st_size, found.st_mtime_ns)
    tail.poll()
    assert [r["step"] for r in tail.records] == [0, 1, 2, 100] and tail.restarts == 0


def _junk_after_a_header(length: int, good: bytes = b"") -> bytes:
    """A member header of the sink's declaring `length` bytes, then `good` (the start of real deflate data, or
    nothing), then zeros to that length: what a crash can leave."""
    header = sink.gzip_member(b"{}\n")[:16] + length.to_bytes(4, "little")
    return (header + good).ljust(length, b"\x00")


def test_a_header_followed_by_junk_is_not_read_whole_at_each_change_of_the_file(tmp_path, monkeypatch):
    """The review of round 6: an unfinished tail whose header declares a length the file holds, the rest zeros.
    Its start fails to inflate at once, so it is not read whole: a look after a change of the file (a `chmod`)
    reads it a block at a time, never in one read past the block, and a look with no change reads nothing."""
    monkeypatch.setattr(evidence._Tail, "GZIP_CHUNK", 64 * 1024)
    first = sink.gzip_member(b"".join(json.dumps(r).encode() + b"\n" for r in _records(3)))
    path = _CountingPath(tmp_path / "gzj.rank0.jsonl.gz")
    path.write_bytes(first + _junk_after_a_header(3 << 20))
    tail = evidence._Tail(path, None)
    _CountingPath.LARGEST[0] = 0
    tail.poll()
    assert [r["step"] for r in tail.records] == [0, 1, 2] and _CountingPath.LARGEST[0] <= 1 << 20
    for _ in range(2):
        os.chmod(path, 0o600 if path.stat().st_mode & 0o077 else 0o644)
        _CountingPath.LARGEST[0] = 0
        tail.poll()
        assert _CountingPath.LARGEST[0] <= 1 << 20, _CountingPath.LARGEST[0]
        _CountingPath.READ[0] = 0
        tail.poll()
        assert _CountingPath.READ[0] <= 2 * evidence._Tail.CHECKED_BYTES
    assert tail.restarts == 0 and tail._offset == len(first)


def test_a_declared_length_read_that_does_not_decode_is_remembered_with_no_look_ahead(tmp_path, monkeypatch):
    """A member whose start is good deflate data and whose declared length, to the file's end, holds junk past it: read
    whole once to its declared length, which does not decode; that is remembered, so the next looks read nothing while
    the file stays as it was, and no look ahead runs over the same bytes. A member after it is still read."""
    monkeypatch.setattr(evidence._Tail, "GZIP_CHUNK", 4096)
    real = sink.gzip_member(b"".join(json.dumps({**r, "pad": os.urandom(400).hex()}).encode() + b"\n"
                                     for r in _records(40)), level=1)
    path = _CountingPath(tmp_path / "gzd.rank0.jsonl.gz")
    path.write_bytes(_junk_after_a_header(len(real) + 50_000, real[20: 20 + 8192]))
    decode, on_the_file = evidence.read_members, []

    def counted(file, *args, **kwargs):
        if not isinstance(file, io.BytesIO):
            on_the_file.append(1)
        return decode(file, *args, **kwargs)

    for module in (evidence, evidence_records): monkeypatch.setattr(module, "read_members", counted)
    tail = evidence._Tail(path, None)
    tail.poll()
    assert tail.records == [] and on_the_file == []
    _CountingPath.READ[0] = 0
    tail.poll()
    assert _CountingPath.READ[0] == 0 and on_the_file == []
    with path.open("ab") as file:
        file.write(sink.gzip_member(b"".join(json.dumps(r).encode() + b"\n" for r in _records(2, start=50))))
    tail.poll()
    assert [r["step"] for r in tail.records] == [50, 51] and tail.left_out == 1


def test_a_member_of_the_sink_s_longer_than_the_chunk_is_read_once_with_no_look_ahead(tmp_path, monkeypatch):
    """The review of round 5: a member longer than `GZIP_CHUNK` is read whole to the length its header declares and
    inflated once; the look ahead through the file (`read_members` on the file itself) is not made."""
    monkeypatch.setattr(evidence._Tail, "GZIP_CHUNK", 1024)
    members = [sink.gzip_member(b"".join(json.dumps({**r, "pad": os.urandom(300).hex()}).encode() + b"\n"
                                         for r in _records(20, start=s)), level=1) for s in (0, 20)]
    assert all(len(member) > 4 * 1024 for member in members)
    path = tmp_path / "gzw.rank0.jsonl.gz"
    path.write_bytes(b"".join(members))
    decode, on_the_file = evidence.read_members, []

    def counted(file, *args, **kwargs):
        if not isinstance(file, io.BytesIO):
            on_the_file.append(1)
        return decode(file, *args, **kwargs)

    for module in (evidence, evidence_records): monkeypatch.setattr(module, "read_members", counted)
    tail = evidence._Tail(path, None)
    tail.poll()
    assert [r["step"] for r in tail.records] == list(range(40)) and on_the_file == []
    assert tail._digest.digest() == hashlib.sha256(path.read_bytes()).digest()


def test_the_sender_reads_whole_members_and_its_offset_is_a_member_start(tmp_path):
    path = tmp_path / "gzw.rank0.jsonl.gz"
    members = [sink.gzip_member(b"".join(json.dumps(r).encode() + b"\n" for r in _records(n, start=s)))
               for s, n in ((0, 3), (3, 2), (5, 6))]
    path.write_bytes(b"".join(members) + members[0][:9])
    lines, end, raw = flight.read_batch(path, 0, 4, 1 << 20)
    assert len(lines) == 5 and end == len(members[0]) + len(members[1]) and raw == members[0] + members[1]
    lines, end2, _ = flight.read_batch(path, end, 50, 1 << 20)
    assert len(lines) == 6 and end2 == sum(map(len, members))
    assert flight.read_lines(path, end2, 50, 1 << 20) == ([], end2)  # the member being written: no new line yet


def test_the_sender_reads_each_conversion_case_s_line_alike_from_either_form(tmp_path):
    cases = [c for c in json.loads((HERE / "fixtures" / "folder_route" / "cases.json").read_text())["cases"]
             if c["kind"] == "conversion"]
    assert len(cases) > 10
    for case in cases:
        line = (bytes.fromhex(case["line_hex"]) if "line_hex" in case else case["line"].encode()) + b"\n"
        plain, gz = tmp_path / "c.rank0.jsonl", tmp_path / "c.rank0.jsonl.gz"
        plain.write_bytes(line)
        gz.write_bytes(sink.gzip_member(line))
        assert flight.read_lines(plain, 0, 50, 4 << 20)[0] == flight.read_lines(gz, 0, 50, 4 << 20)[0], case["name"]


def test_runs_lists_a_gzip_run_and_says_a_rank_kept_in_both_forms(tmp_path):
    text = b"".join(json.dumps(r).encode() + b"\n" for r in _records(30, run_id="lst"))
    (tmp_path / "lst.rank0.jsonl.gz").write_bytes(sink.gzip_member(text[: len(text) // 2]) +
                                                 sink.gzip_member(text[len(text) // 2:]))
    found = runs.discover_runs(tmp_path)
    assert [run["run_id"] for run in found] == ["lst"]
    assert found[0]["files"][0].name == "lst.rank0.jsonl.gz"
    assert runs._first_record(tmp_path / "lst.rank0.jsonl.gz")["step"] == 0
    assert runs._last_record(tmp_path / "lst.rank0.jsonl.gz")["step"] == 29
    (tmp_path / "lst.rank0.jsonl").write_bytes(text)
    found = runs.discover_runs(tmp_path)
    assert found[0]["files"][0].name == "lst.rank0.jsonl"
    assert [p.name for p in found[0]["other_forms"][0]] == ["lst.rank0.jsonl.gz"]
    row = runs._local_row(found[0], None)
    assert "lst.rank0.jsonl.gz" in row["other_form"]["detail"]
    text = runs.listing_text(runs.list_runs(tmp_path), str(tmp_path), None)  # what `python -m tensorquill runs` prints
    assert "lst.rank0.jsonl.gz holds a rank's records in the gzip form" in text


def test_the_other_form_note_leaves_the_ranks_unknown_note_as_it_was(tmp_path):
    """The listing's notes for a run whose evidence has a `detail` and the state `ranks_unknown`: the detail
    alone, as before the gzip form (the other-form note had been put between the two branches, so such a run
    of plain files gained "None of its ranks have no current report"; found by the lane's review)."""
    text = b"".join(json.dumps(r).encode() + b"\n" for r in _records(5, run_id="lst"))
    (tmp_path / "lst.rank0.jsonl").write_bytes(text)
    rows = [dict(row) for row in runs.list_runs(tmp_path)]
    rows[0]["evidence"] = {**(rows[0].get("evidence") or {}), "state": "ranks_unknown", "detail": "a detail said once",
                           "unknown_ranks": None, "judged_ranks": 1}
    said = runs.listing_text(rows, str(tmp_path), None)
    assert "a detail said once" in said and "of its ranks have no current report" not in said
    rows[0]["evidence"].pop("detail")
    rows[0]["evidence"]["unknown_ranks"] = 2
    rows[0]["other_form"] = {"detail": "the other form's note"}
    said = runs.listing_text(rows, str(tmp_path), None)
    assert "2 of its ranks have no current report (1 judged)" in said and "the other form's note" in said


def test_a_large_gzip_file_s_tail_is_its_last_members(tmp_path):
    lines = [json.dumps({**r, "pad": "y" * 3000}).encode() + b"\n" for r in _records(600, run_id="big")]
    path = tmp_path / "big.rank0.jsonl.gz"
    path.write_bytes(b"".join(sink.gzip_member(b"".join(lines[at:at + 50])) for at in range(0, 600, 50)))
    tail, whole, at = runs._tail_from(path)
    assert not whole and at > 0
    assert json.loads(tail[-1])["step"] == 599 and len(tail) < 600
    attempts, complete = runs._scan_file(path, at)
    assert complete and attempts == {0: [("big", 1)]}


def test_compare_and_the_mcp_server_take_a_gzip_capture(tmp_path):
    case = record_generator.generate(7)
    text = next(iter(case.files().values())).encode()
    plain, gz = _both(tmp_path, text, members=3)
    source = mcp_server.Source(gz)
    assert source.locate()[0] == "capture"
    assert source.capture(gz)[0] == source.capture(plain)[0]
    assert compare._read_local(gz) == compare._read_local(plain)
    beside = gz.with_name("run.rank0.evidence.json")
    beside.write_text("{}")
    assert mcp_server.Source(beside)._records_beside(beside, {}) == gz


# --- init: the setting ------------------------------------------------------------------------------------


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 1))


def _train(session, model, steps: int) -> None:
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    for _ in range(steps):
        model(torch.randn(2, 4)).sum().backward()
        opt.step()
        opt.zero_grad()
    session.close()


def test_init_writes_the_gzip_form_when_asked_and_keeps_a_rank_s_form_after(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = _model()
    _train(tensorquill.init(model, run_id="gzi", every=3, compress="gzip", heartbeat_seconds=None), model, 7)
    out = tmp_path / "tensorquill-out"
    assert (out / "gzi.rank0.jsonl.gz").exists() and not (out / "gzi.rank0.jsonl").exists()
    assert (out / "gzi.rank0.end.json").exists()
    assert sink.read_end_marker(out / "gzi.rank0.jsonl.gz")["state"] == "closed"
    assert len(evidence.read_jsonl(out / "gzi.rank0.jsonl.gz")[0]) == 7
    # A resumed session without compress= keeps the gzip form, and says so once.
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        _train(tensorquill.init(model, run_id="gzi", every=3, heartbeat_seconds=None), model, 2)
    assert any("keeps one form" in str(w.message) for w in said)
    assert not (out / "gzi.rank0.jsonl").exists()
    assert len(evidence.read_jsonl(out / "gzi.rank0.jsonl.gz")[0]) == 9
    monkeypatch.setenv("TENSORQUILL_COMPRESS", "gzip")
    _train(tensorquill.init(model, run_id="gze", every=3, heartbeat_seconds=None), model, 2)
    assert (out / "gze.rank0.jsonl.gz").exists()


def test_an_environment_value_it_does_not_know_is_said_and_the_plain_form_written(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TENSORQUILL_COMPRESS", "zstd")
    model = _model()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        _train(tensorquill.init(model, run_id="envbad", every=3, heartbeat_seconds=None), model, 2)
    assert any("TENSORQUILL_COMPRESS is 'zstd'" in str(w.message) for w in said)
    assert (tmp_path / "tensorquill-out" / "envbad.rank0.jsonl").exists()


def test_a_gzip_file_given_by_name_is_read_even_beside_its_plain_twin(tmp_path):
    text = b"".join(json.dumps(r).encode() + b"\n" for r in _records(4, run_id="twin"))
    (tmp_path / "twin.rank0.jsonl").write_bytes(text)
    (tmp_path / "twin.rank0.jsonl.gz").write_bytes(sink.gzip_member(text))
    (found,) = runs.discover_runs(tmp_path / "twin.rank0.jsonl.gz")
    assert found["files"][0].name == "twin.rank0.jsonl.gz"


def test_init_refuses_a_form_it_does_not_know_and_compress_with_a_sink(tmp_path):
    with pytest.raises(ValueError):
        tensorquill.init(_model(), run_id="bad", compress="zstd")
    with pytest.raises(ValueError):
        tensorquill.init(_model(), run_id="bad", compress="gzip", sink=sink.MemorySink())
