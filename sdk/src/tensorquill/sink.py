"""Where captured records go. The capture path only ever calls `write` from a worker thread."""

from __future__ import annotations

import errno
import glob
import json
import math
import os
import re
import stat as _stat
import struct
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Iterator, NamedTuple, Protocol

from .identity import is_scalar_record
from .jsontext import loads as _json_loads
from .manifest import _say, keep_private, process_scratch_path, thread_scratch_path

try:  # POSIX only; where there is none, a records file is written unlocked
    import fcntl as _fcntl
except ImportError:  # pragma: no cover  Windows
    _fcntl = None  # type: ignore[assignment]


class Sink(Protocol):
    def write(self, records: list[dict[str, Any]]) -> None: ...

    def close(self) -> None: ...


class MemorySink:
    """Keeps records in a list. For tests and notebooks."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def write(self, records: list[dict[str, Any]]) -> None:
        with self._lock:
            self.records.extend(records)

    def close(self) -> None:
        pass


def _finite(value: Any) -> Any:
    """JSON has no NaN or infinity, and an overflow is exactly what must not be lost."""
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        # A tuple is written as a list, as `json.dumps` writes it; a NaN in it raised before.
        return [_finite(item) for item in value]
    return value


def _brief(error: BaseException | None) -> str:
    try:
        return f"{type(error).__name__}: {error}"[:200]
    except Exception:  # noqa: BLE001  an error whose str() raises
        return type(error).__name__


def _ends_torn(path: Path) -> bool:
    """Whether `path` is a non-empty file whose last byte is not a newline: a line that a killed
    process left half written. Never raises: a file that cannot be read is opened as before."""
    try:
        with path.open("rb") as file:
            file.seek(0, os.SEEK_END)
            if file.tell() == 0:
                return False
            file.seek(-1, os.SEEK_END)
            return file.read(1) != b"\n"
    except OSError:
        return False


# --- The records file's name ---------------------------------------------------------------
#
# `init` writes `<run_id>.rank<N>.jsonl`. A process that finds that file locked by another writer
# of the same run ID and rank writes `<run_id>.rank<N>.<pid>.jsonl` (`JsonlSink`, `lock=True`). A run
# ID may hold dots (`run-slurm1234.0`), so the name is read from the right, and the rank and the
# pid are ASCII digits only: `x.rank0.bak.jsonl`, a copy, is no records file of `init`'s.
#
# The gzip form (`init(compress="gzip")`, lane GZ) is the same name with `.gz` after it:
# `<run_id>.rank<N>.jsonl.gz`. Both forms share one stem, the name without `.jsonl` or `.jsonl.gz`
# (`records_stem`), so the files beside a records file keep their names whatever its form:
# `<stem>.end.json`, `<stem>.stop.json`, `<stem>.beat.json`, `<stem>.offset`, `<stem>.settings.json`
# and `<stem>.evidence.json`. A folder that holds both forms of one rank's file (`x.rank0.jsonl` and
# `x.rank0.jsonl.gz`: a copy made by hand, as `gzip -k` makes one) is read from the plain one, and every
# reader that lists the folder says so; the two are never merged.

RECORDS_SUFFIX = ".jsonl"
GZIP_SUFFIX = ".jsonl.gz"
RECORDS_SUFFIXES = (GZIP_SUFFIX, RECORDS_SUFFIX)  # the longer first, so a gzip name is read as one
_RECORDS_NAME = re.compile(r"^(?P<run_id>.+)\.rank(?P<rank>[0-9]+)(?:\.(?P<pid>[0-9]+))?\.jsonl(?P<gz>\.gz)?$")


def records_suffix(path: str | Path) -> str | None:
    """`.jsonl.gz` or `.jsonl` when `path`'s name ends so, else None. The one test of a records file's
    form: `Path.suffix` of a gzip records file is `.gz`."""
    name = Path(path).name
    for suffix in RECORDS_SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix):
            return suffix
    return None


def is_records_path(path: str | Path) -> bool:
    """Whether `path` is named as a records file of either form (`.jsonl` or `.jsonl.gz`)."""
    return records_suffix(path) is not None


def is_gzip_records(path: str | Path) -> bool:
    """Whether `path` is named as a records file in the gzip form (`.jsonl.gz`)."""
    return records_suffix(path) == GZIP_SUFFIX


def records_stem(path: str | Path) -> str:
    """The name of `path` without `.jsonl.gz` or `.jsonl`: what the files beside it start with. A
    name of neither form is returned whole."""
    name = Path(path).name
    suffix = records_suffix(name)
    return name[: -len(suffix)] if suffix else name


def beside_records(path: str | Path, ending: str) -> Path:
    """`<stem><ending>` in `path`'s folder (`records_stem`), for either form."""
    path = Path(path)
    return path.with_name(records_stem(path) + ending)


def other_form(path: str | Path) -> Path | None:
    """The same records file in the other form (`x.jsonl` for `x.jsonl.gz` and back), None for a
    name of neither form."""
    path = Path(path)
    suffix = records_suffix(path)
    if suffix is None:
        return None
    return path.with_name(records_stem(path) + (RECORDS_SUFFIX if suffix == GZIP_SUFFIX else GZIP_SUFFIX))


def _descriptor_ends_torn(file: Any) -> bool:
    """`_ends_torn` read through `file`'s own descriptor (opened for reading too), so that no other
    descriptor of the file is opened and closed in this process: where `flock` is a POSIX record
    lock in disguise (Linux's NFS client emulates it as one), that close would drop the lock. Never
    raises: a file that cannot be read is opened as before."""
    try:
        file.flush()
        fd = file.fileno()
        size = os.fstat(fd).st_size
        if size == 0:
            return False
        return os.pread(fd, 1, size - 1) != b"\n"
    except (OSError, AttributeError, ValueError):
        return False


def records_file_name(run_id: str, rank: int, pid: int | None = None, *, compress: str | None = None) -> str:
    """`<run_id>.rank<rank>.jsonl`, or `<run_id>.rank<rank>.<pid>.jsonl` for a second writer; with
    `compress="gzip"`, the same with `.jsonl.gz`."""
    suffix = GZIP_SUFFIX if compress == "gzip" else RECORDS_SUFFIX
    return f"{run_id}.rank{rank}" + (f".{pid}" if pid is not None else "") + suffix


def records_file_parts(path: str | Path) -> tuple[str, int, int | None] | None:
    """(run ID, rank, pid) of a file named as `records_file_name` names one, the pid None for the
    first writer's; None for any other name."""
    found = _RECORDS_NAME.fullmatch(Path(path).name)
    if found is None:
        return None
    pid = found.group("pid")
    return found.group("run_id"), int(found.group("rank")), None if pid is None else int(pid)


def writers_of(path: str | Path) -> list[Path]:
    """Every file in `path`'s folder that `init` wrote for the same run ID and rank as `path`, in
    `path`'s form: the first writer's `<run_id>.rank<N>.jsonl` first, when it is there, then each second
    writer's `<run_id>.rank<N>.<pid>.jsonl` by pid (`.jsonl.gz` for a gzip file; a second writer writes
    the form its first writer's file has). `[path]` for a file of another name, and for one whose
    folder cannot be read. Never raises."""
    path = Path(path)
    parts = records_file_parts(path)
    if parts is None:
        return [path]
    run_id, rank, _ = parts
    suffix = records_suffix(path) or RECORDS_SUFFIX
    try:
        names = glob.glob(glob.escape(str(path.parent / f"{run_id}.rank{rank}")) + "*" + suffix)
    except Exception:  # noqa: BLE001
        return [path]
    found: list[tuple[int, Path]] = []
    for name in names:
        theirs = records_file_parts(name)
        if (theirs is not None and theirs[:2] == (run_id, rank) and records_suffix(name) == suffix
                and Path(name).is_file()):
            found.append((-1 if theirs[2] is None else theirs[2], path.parent / Path(name).name))
    found.sort()
    files = [file for _, file in found]
    return files if path in files else [path, *files]


def writers_block(path: str | Path) -> dict[str, Any] | None:
    """What a reader of one records file says when its rank has more than one writer's file beside
    it (`writers_of`): `{"state": "several", "files": [...names...], "detail": ...}`; None when
    `path` is its rank's only file. Two processes wrote the same run ID and rank at once: each file
    holds one process's records, and neither is the rank's whole."""
    files = writers_of(path)
    if len(files) < 2:
        return None
    names = [file.name for file in files]
    return {
        "state": "several",
        "files": names,
        "detail": (f"{len(names)} processes wrote the same run ID and rank at once, each in a file of its own "
                   f"({', '.join(names)}): {Path(path).name} holds one of them, not the rank's whole. Give each "
                   "process its own rank (start it under torchrun or srun, or set RANK and WORLD_SIZE) or its own "
                   "run_id="),
    }


# --- The gzip form: members (lane GZ; the owner's decision of Nov 28, 2026) -----------------------
#
# A gzip records file is gzip members joined end to end, one member for each `write` (each batch the
# writer thread flushes), each holding the same JSON lines as the plain form, unchanged. A file of
# joined members is an ordinary `.gz`: `zcat`, `gzip.open` and pandas read it whole. Each member the
# sink writes has a fixed header of 20 bytes with one extra field (RFC 1952 section 2.3.1.1), subfield
# `TQ` of 4 bytes: the member's whole length in bytes, little-endian, header and trailer included. A
# reader that knows nothing of it passes over it, as the RFC says. It is what lets a reader tell a
# member still being written from one a killed job left cut short (below) without waiting for more.
#
# One reading rule, in every reader here and in the server's folder reader (`server/src/folder/gz.rs`):
#
# - A member starts at the file's start or where the one before it ended. It is complete when its
#   deflate data ends exactly where its header's length says (or, for a member with no `TQ` field, a
#   `gzip` tool's, where its deflate data ends), and its trailer's CRC-32 and length match the text.
#   Its text is at most `MEMBER_MOST_BYTES` (256 MiB, the converter's largest batch); one longer is not
#   complete, and is read no further than that, so a hostile or broken file cannot make a reader inflate
#   more of one member (the reader's peak is about twice a member's text). A complete member whose text does not end in a newline (no writer of ours makes one) is read
#   with one added, so its last line never runs into the next member's first.
# - A member that is not complete is cut when a complete member that the sink wrote (its fixed header,
#   found by its first 4 bytes and its `TQ` field) starts after it: a writer writes each member whole and
#   in order, so the one before can no longer be finished. That is what a new session leaves when it
#   appends after a killed job's cut member. The bytes from the cut member to the next complete member
#   are passed over and stand as ONE line that is not a JSON object (`CUT_LINE`), in its place among the
#   lines: every reader counts it as it counts a line torn by a killed process in the plain form (the
#   same counters: `read_jsonl`'s lines left out, the sender's `skipped_lines`, the server's
#   `lines_skipped`), and no reader parses it as a record.
# - A member that is not complete with no complete member after it is still being written, or is the
#   last thing a killed job wrote: a live reader (the sender, the watcher, the server's folder reader)
#   waits there, its offset at that member's start, as it waits on a last line with no newline; a
#   reader of the whole file counts it as one cut line, as it counts a torn last line.
#
# So a live reader's offset counts the file's (compressed) bytes and is always at a member's start;
# the bytes before it never change in an append-only file, and the identity windows (`flight.py`'s
# offset file, the server's offsets object) are taken over those bytes unchanged.

COMPRESS_FORMS = ("gzip",)
COMPRESS_ENV = "TENSORQUILL_COMPRESS"
# The level the sink compresses at (zlib's 1 to 9). Measured on Nov 29, 2026 (M1 Pro, macOS, load 7 to 10), on
# protocol 5 records of a CPU run of 400 steps at every=50, the writer's median time for a block of 49 lines and
# the file's size against the plain form: a wide model (21.7 KB a line) plain 17 ms; level 1 22 ms and 32.2%;
# 3 27 ms and 30.3%; 6 40 ms and 27.8%; 9 74 ms and 26.9%. A small model (730 bytes a line): plain 0.9 ms; 1 1.0 ms
# and 32.3%; 6 1.5 ms and 28.9%; 9 1.8 ms and 28.6%. Level 6, gzip's own default, takes most of what 9 saves for
# about half its time; the writer runs off the training thread.
GZIP_LEVEL = 6
# A write's text goes into members of at most this many bytes, cut at line ends (one line longer than
# this is a member of its own): far below `MEMBER_MOST_BYTES`, so a reader's bound is never reached by
# a file the sink wrote.
MEMBER_WRITE_BYTES = 16 << 20
MEMBER_MOST_BYTES = 256 << 20
# What stands for the bytes of a cut member among the lines (see above): not JSON, not blank.
CUT_LINE = b"tensorquill: a gzip member cut short (a killed write) was passed over here\n"
_TQ_MAGIC = b"\x1f\x8b\x08\x04"  # ID1 ID2, CM deflate, FLG with FEXTRA alone
_TQ_EXTRA = b"\x08\x00TQ\x04\x00"  # XLEN 8, subfield TQ of 4 bytes
_TQ_HEADER = 20
_HEADER_MOST = 128 * 1024  # a member header longer than this (a name or comment that never ends) is not one
_READ_BLOCK = 1 << 20


def gzip_member(text: bytes, level: int = GZIP_LEVEL) -> bytes:
    """`text` as one gzip member with the sink's fixed header (its whole length in the `TQ` field)."""
    compressor = zlib.compressobj(level, zlib.DEFLATED, -15)
    body = compressor.compress(text) + compressor.flush()
    total = _TQ_HEADER + len(body) + 8
    header = _TQ_MAGIC + b"\x00\x00\x00\x00" + b"\x00\xff" + _TQ_EXTRA + struct.pack("<I", total)
    return header + body + struct.pack("<II", zlib.crc32(text) & 0xFFFFFFFF, len(text) & 0xFFFFFFFF)


def gzip_members(text: bytes, level: int = GZIP_LEVEL, most: int | None = None) -> list[bytes]:
    """`text` (whole lines) as members of at most `most` (`MEMBER_WRITE_BYTES`) bytes of text each, cut at line
    ends; one line longer than that is a member of its own."""
    most = MEMBER_WRITE_BYTES if most is None else most
    members: list[bytes] = []
    start = 0
    while start < len(text):
        end = len(text)
        if end - start > most:
            cut = text.rfind(b"\n", start, start + most)
            end = cut + 1 if cut >= 0 else (text.find(b"\n", start + most) + 1 or len(text))
        members.append(gzip_member(text[start:end], level))
        start = end
    return members


class MembersRead(NamedTuple):
    """What `read_members` read: the text of the complete members, a `CUT_LINE` in place of each cut
    one; the offset after the last member read or passed over (a member's start); how many cut members
    were passed over; how many complete members were read; and whether it stopped at a member that is
    not complete and may still be (a live reader waits there)."""

    data: bytes
    end: int
    cut: int
    members: int
    waiting: bool


def _read_at(file: Any, at: int, size: int) -> bytes:
    file.seek(at)
    return file.read(size)


def _header_at(file: Any, at: int, size: int) -> tuple[str, int, int | None]:
    """The member header at `at`: `("ok", its length, the TQ length or None)`, `("short", 0, None)`
    when the file ends inside it, or `("bad", 0, None)` when it is not a gzip member's header."""
    head = _read_at(file, at, min(size - at, _HEADER_MOST))
    whole = at + len(head) >= size  # the read reached the file's end
    if len(head) < 10:
        return ("short", 0, None) if b"\x1f\x8b\x08".startswith(head[:3]) else ("bad", 0, None)
    if head[:3] != b"\x1f\x8b\x08" or head[3] & 0xE0:
        return "bad", 0, None
    flags, pos, declared = head[3], 10, None
    if flags & 0x04:
        if len(head) < pos + 2:
            return ("short", 0, None) if whole else ("bad", 0, None)
        (xlen,) = struct.unpack_from("<H", head, pos)
        pos += 2
        if len(head) < pos + xlen:
            return ("short", 0, None) if whole else ("bad", 0, None)
        extra, i = head[pos:pos + xlen], 0
        while i + 4 <= xlen:
            (length,) = struct.unpack_from("<H", extra, i + 2)
            if i + 4 + length > xlen:
                return "bad", 0, None
            if extra[i:i + 2] == b"TQ" and length == 4:
                (declared,) = struct.unpack_from("<I", extra, i + 4)
            i += 4 + length
        pos += xlen
    for flag in (0x08, 0x10):  # FNAME, FCOMMENT: text ending in a zero byte
        if flags & flag:
            nul = head.find(b"\x00", pos)
            if nul < 0:
                return ("short", 0, None) if whole else ("bad", 0, None)
            pos = nul + 1
    if flags & 0x02:  # FHCRC
        pos += 2
        if len(head) < pos:
            return ("short", 0, None) if whole else ("bad", 0, None)
    if declared is not None and declared < pos + 10:
        return "bad", 0, None
    return "ok", pos, declared


def _inflate(file: Any, at: int, stop: int, most: int) -> tuple[str, bytes, int]:
    """Raw deflate data from `at`, read no further than `stop`: `("done", text, the offset after the
    deflate data)`, `("short", b"", 0)` when `stop` came first, or `("bad", b"", 0)` for data that is not
    deflate or a text longer than `most`. No text past `most` + 1 bytes is inflated; the pieces and the
    text joined from them are held together for a moment, so the peak is about twice the text (211 MiB
    for a member of 101 MiB of text, measured by the lane's review on Nov 29, 2026)."""
    inflater = zlib.decompressobj(-15)
    pieces: list[bytes] = []
    total = 0
    pos = at
    while pos < stop:
        chunk = _read_at(file, pos, min(_READ_BLOCK, stop - pos))
        if not chunk:
            break
        try:
            piece = inflater.decompress(chunk, most + 1 - total)
        except zlib.error:
            return "bad", b"", 0
        total += len(piece)
        pieces.append(piece)
        if total > most or inflater.unconsumed_tail:
            return "bad", b"", 0  # past the bound: read no further
        if inflater.eof:
            return "done", b"".join(pieces), pos + len(chunk) - len(inflater.unused_data)
        pos += len(chunk)
    return "short", b"", 0


def _member_at(file: Any, at: int, size: int, most: int) -> tuple[str, bytes, int]:
    """The member at `at`: `("done", its text, its end)`, `("short", b"", 0)` (not complete, and the file
    ends inside it) or `("bad", b"", 0)` (not complete, and more bytes will not make it so)."""
    state, length, declared = _header_at(file, at, size)
    if state != "ok":
        return state, b"", 0
    if declared is not None:
        if at + declared > size:
            return "short", b"", 0
        stop = at + declared - 8
        state, text, ended = _inflate(file, at + length, stop, most)
        if state != "done" or ended != stop:
            return "bad", b"", 0
    else:
        state, text, stop = _inflate(file, at + length, size, most)
        if state != "done":
            return state, b"", 0
        if stop + 8 > size:
            return "short", b"", 0
    trailer = _read_at(file, stop, 8)
    if len(trailer) != 8:
        return "short", b"", 0
    crc, length_mod = struct.unpack("<II", trailer)
    if crc != zlib.crc32(text) & 0xFFFFFFFF or length_mod != len(text) & 0xFFFFFFFF:
        return "bad", b"", 0
    return "done", text, stop + 8


def _next_member(file: Any, after: int, size: int, most: int) -> tuple[int, bytes, int] | None:
    """The first complete member the sink wrote (its fixed header) that starts at or after `after`:
    `(start, text, end)`, or None. The bytes are searched a block at a time for its first 4 bytes."""
    pos = after
    while pos < size:
        window = _read_at(file, pos, min(_READ_BLOCK, size - pos))
        if len(window) < len(_TQ_MAGIC):
            return None
        found = window.find(_TQ_MAGIC)
        while found >= 0:
            start = pos + found
            header = _read_at(file, start, _TQ_HEADER)
            if len(header) == _TQ_HEADER and header[10:16] == _TQ_EXTRA:
                state, text, end = _member_at(file, start, size, most)
                if state == "done":
                    return start, text, end
            found = window.find(_TQ_MAGIC, found + 1)
        if pos + len(window) >= size:
            return None
        pos += len(window) - (len(_TQ_MAGIC) - 1)  # a magic across two blocks is found in the second
    return None


def read_members(
    file: Any, offset: int, size: int, *, most_bytes: int | None = None, most_lines: int | None = None,
    final: bool = False, most: int = MEMBER_MOST_BYTES, units: list[tuple[int, int, bytes, bool]] | None = None,
) -> MembersRead:
    """The members of a gzip records file `file` (opened for reading in binary) from `offset`, a member's
    start, to `size`, by the reading rule above: complete members until their text reaches `most_bytes` or
    `most_lines` lines (at least one member is read), a `CUT_LINE` for each cut member passed over. With
    `final` (a reader of the whole file), a member that is not complete at the end counts as one cut
    line and the end is `size`; without it the read stops there, `waiting`. Raises what reading raises.

    `units`, when given, gets each unit read, in order, as `(start, end, text, cut)`: a complete member's
    range in the file and its text (a newline added when it had none), or a cut member's range, from its start
    to the start of the complete member after it (or to `size`, with `final`), with `CUT_LINE` as its text.
    The flight sender places each line it sends by them (the upload proof's `source_start` and `source_end`)."""
    pieces: list[bytes] = []
    total = lines = members = cut = 0
    at = offset
    waiting = False
    while at < size:
        if members and ((most_bytes is not None and total >= most_bytes)
                        or (most_lines is not None and lines >= most_lines)):
            break
        state, text, end = _member_at(file, at, size, most)
        if state != "done":
            found = _next_member(file, at + 1, size, most)
            if found is None:
                if final:
                    pieces.append(CUT_LINE)
                    cut += 1
                    if units is not None:
                        units.append((at, size, CUT_LINE, True))
                    at = size
                else:
                    waiting = True
                break
            pieces.append(CUT_LINE)
            cut += 1
            total += len(CUT_LINE)
            lines += 1
            if units is not None:
                units.append((at, found[0], CUT_LINE, True))
            at, text, end = found
        if text and not text.endswith(b"\n"):
            text += b"\n"
        pieces.append(text)
        total += len(text)
        lines += text.count(b"\n")
        members += 1
        if units is not None:
            units.append((at, end, text, False))
        at = end
    return MembersRead(b"".join(pieces), at, cut, members, waiting)


def read_records(path: str | Path) -> tuple[bytes, int]:
    """A records file's text, either form, and how many gzip members were cut (0 for a plain file):
    the plain form's bytes as they are; the gzip form's complete members, each cut one standing as one
    `CUT_LINE` (see the reading rule above), read to the file's end. The one reader of a whole records
    file. Raises what reading raises."""
    path = Path(path)
    if not is_gzip_records(path):
        return path.read_bytes(), 0
    with path.open("rb") as file:
        found = read_members(file, 0, os.fstat(file.fileno()).st_size, final=True)
    return found.data, found.cut


def records_lines(path: str | Path) -> Iterator[bytes]:
    """The lines of a records file, either form, a line at a time with its newline (a last line with
    none as it is): the plain form read a line at a time, the gzip form a member at a time, each cut
    member as one `CUT_LINE`. One member is read at a time: its text, the pieces it was joined from and
    its lines are held together, about three times the text at the peak. Raises what opening raises."""
    path = Path(path)
    if not is_gzip_records(path):
        with path.open("rb") as file:
            yield from file
        return
    with path.open("rb") as file:
        size = os.fstat(file.fileno()).st_size
        at = 0
        while at < size:
            found = read_members(file, at, size, most_bytes=1, final=True)
            if found.end <= at:
                return
            yield from found.data.splitlines(keepends=True)
            at = found.end


def resolve_records_path(path: str | Path, compress: str | None) -> tuple[Path, str | None]:
    """The records file a session writes for `path` (a name in the plain form) and `compress`, and what
    to say once when it is not the form asked for: the form a rank's file already has is kept (a
    session that appends to a rank's file keeps its form, so the file is one form or the other); when
    both forms are there, the plain one, which every reader reads first. None to say when the file
    is new or of the form asked for."""
    plain = Path(path)
    if records_suffix(plain) == GZIP_SUFFIX:
        plain = plain.with_name(records_stem(plain) + RECORDS_SUFFIX)
    gz = plain.with_name(records_stem(plain) + GZIP_SUFFIX)
    wanted = gz if compress == "gzip" else plain
    try:
        has_plain, has_gz = plain.exists(), gz.exists()
    except OSError:
        return wanted, None
    if has_plain and has_gz:
        return plain, (f"tensorquill.init found both {plain.name} and {gz.name} for this rank, so this session "
                       f"appends to {plain.name}, the one every reader reads; {gz.name} is not read while both "
                       "are there. Move one of them away.")
    if compress == "gzip" and has_plain:
        return plain, (f"tensorquill.init was asked for compress='gzip', but {plain.name} is already this rank's "
                       f"records file in the plain form, so this session appends to it in that form: a rank's file "
                       "keeps one form.")
    if compress != "gzip" and has_gz:
        return gz, (f"tensorquill.init found {gz.name}, this rank's records file in the gzip form, so this session "
                    "appends gzip members to it although compress= was not given: a rank's file keeps one form.")
    return wanted, None



# --- Where init's default records file goes ------------------------------------------------
#
# `init` writes `tensorquill-out/<run_id>.rank<N>.jsonl` under the working folder. In containers
# and on managed services that folder is often read-only, and a records file there cannot be made.
# Then, at the start of a run only, `init` writes the same file name under a folder of the
# temporary folder (`fallback_folder`) and says so once; a failure once the file is open is not
# answered here (capture stops, as before). TensorQuill has no setting of its own for the folder:
# `sink=tensorquill.JsonlSink(path)` chooses any file, and TMPDIR moves the fall back.

OUTPUT_FOLDER = "tensorquill-out"

# What making or opening the working folder's records file can raise that the fall back answers: no
# permission (EACCES, EPERM; Python's PermissionError), a read-only file system (EROFS, a plain OSError,
# not a PermissionError, as transformers' utils/hub.py notes beside its own handling of it, read Dec 4,
# 2026), and a place that is not there or not a folder (ENOENT: a working folder deleted under the job,
# where os.getcwd() fails too; ENOTDIR; EEXIST: a file named tensorquill-out). Any other error (a full
# disk, ENOSPC) is raised out of init as before.
NOT_WRITABLE_ERRNOS = frozenset({errno.EACCES, errno.EPERM, errno.EROFS})
FALLBACK_ERRNOS = NOT_WRITABLE_ERRNOS | {errno.ENOENT, errno.ENOTDIR, errno.EEXIST}


def not_writable(error: BaseException) -> bool:
    """Whether `error` says a place cannot be written for a permission or a read-only file system."""
    return isinstance(error, OSError) and error.errno in NOT_WRITABLE_ERRNOS


def falls_back(error: BaseException) -> bool:
    """Whether `init` answers `error`, raised making or opening its default records file in the working folder,
    with the fall back folder (`FALLBACK_ERRNOS`)."""
    return isinstance(error, OSError) and error.errno in FALLBACK_ERRNOS


def fallback_folder() -> tuple[Path, tuple[int, int]]:
    """The folder a records file goes to when its own cannot be written, and what tells it apart (its device
    and inode, for `fallback_folder_unchanged`): `<tempfile.gettempdir()>/tensorquill-out`, made with mode 0700
    when it is not there. A shared temporary folder (`/tmp`) is writable by every user, so a folder found there
    is taken only when it is a real folder (not a link), belongs to this user and no one else may read, write or
    enter it (no group or other bit); otherwise `tensorquill-out-<uid>` beside it, under the same rule. The name
    is fixed, not made up at each start, so a run started again falls back to the same file and appends to it.
    A temporary folder that every user may write and that has no sticky bit (`/tmp` has it, mode 1777) is not
    used at all: there any user may rename or remove another's folder.

    The folder is never removed once made, not even when `init` is undone: another process (another rank)
    may have checked it and be about to open its own file in it. The caller checks it again once its file is
    open (`fallback_folder_unchanged`), since the open makes a missing folder again at the umask's mode.

    `tempfile.gettempdir()` tries TMPDIR, TEMP and TMP, then the platform's places (`/tmp`, `/var/tmp`,
    `/usr/tmp` on POSIX), then the working folder, and takes the first in which it can make and write a file
    (`tempfile._candidate_tempdir_list` and `_get_default_tempdir`, read in Python 3.12's source on Dec 4,
    2026); the answer is kept for the process, so TMPDIR is read once. PyTorch's compile cache makes
    `torchinductor_<user>` under it for the same reason (`torch/_inductor/runtime/cache_dir_utils.py`); the
    uid is used here, not the user name, which can fail to resolve in a container that runs under a uid with
    no entry in its password file.

    Raises the `OSError` that stops it (no temporary folder, one that cannot be written, or a
    `PermissionError` for a temporary folder without the sticky bit, or when neither name is this user's own
    folder). Where Python has no `os.getuid` (Windows), the user's temporary folder is the user's own, and
    `tensorquill-out` there is taken with no look at modes, which Windows does not keep."""
    base = Path(tempfile.gettempdir())
    shared = base / OUTPUT_FOLDER
    getuid = getattr(os, "getuid", None)
    if getuid is None:  # pragma: no cover  Windows
        shared.mkdir(mode=0o700, exist_ok=True)
        return shared, _identity(os.lstat(shared))
    held = os.stat(base)
    if held.st_mode & 0o022 and not held.st_mode & _stat.S_ISVTX:
        raise PermissionError(errno.EACCES, f"the temporary folder {base} can be written by others (its group or "
                                            "every user) and has no sticky bit, so they could remove or replace a "
                                            "folder made there")
    uid = getuid()
    own = base / f"{OUTPUT_FOLDER}-{uid}"
    for folder in (shared, own):
        try:
            folder.mkdir(mode=0o700)
        except FileExistsError:
            info = os.lstat(folder)
            if _stat.S_ISDIR(info.st_mode) and info.st_uid == uid and not info.st_mode & 0o077:
                return folder, _identity(info)  # its mode is left as found: one its owner cannot write stops
        else:
            # The umask applies to mkdir's mode (0277 gives 0500, which its owner cannot write), so the mode is
            # set once made. The folder was made here, in a folder others cannot rename in (checked above).
            os.chmod(folder, 0o700)
            return folder, _identity(os.lstat(folder))
    raise PermissionError(errno.EACCES, f"neither {shared} nor {own} is a folder of this user's own that no one "
                                        "else may read or write (each is another user's, a link, or open to others)")


def fallback_folder_unchanged(folder: Path, identity: tuple[int, int]) -> bool:
    """Whether `folder` is still the folder `fallback_folder` gave (same device and inode, a real folder) and
    still closed to others (no group or other bit; not looked at where there is no `os.getuid`). False when it
    was removed and made again (by an open's `mkdir`, at the umask's mode), replaced, or cannot be read. Never
    raises."""
    try:
        info = os.lstat(folder)
        if not _stat.S_ISDIR(info.st_mode) or _identity(info) != identity:
            return False
        return not hasattr(os, "getuid") or not info.st_mode & 0o077
    except Exception:  # noqa: BLE001
        return False


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def fallen_back_files(name: str) -> list[Path]:
    """The records files of `name` (`records_file_name`, in either form) that this user has under the fall back
    folders (`fallback_folder`'s two names), for `init` to name when it can write the working folder: a run
    that fell back at an earlier start writes a second file in another place at this one. Looks only; makes
    nothing. Never raises (an empty list when it cannot look)."""
    found: list[Path] = []
    try:
        getuid = getattr(os, "getuid", None)
        base = Path(tempfile.gettempdir())
        folders = [base / OUTPUT_FOLDER] + ([base / f"{OUTPUT_FOLDER}-{getuid()}"] if getuid else [])
        stem = records_stem(name)
        for folder in folders:
            for ending in (RECORDS_SUFFIX, GZIP_SUFFIX):
                candidate = folder / (stem + ending)
                try:
                    info = os.lstat(candidate)
                except OSError:
                    continue
                if _stat.S_ISREG(info.st_mode) and (getuid is None or info.st_uid == getuid()):
                    found.append(candidate)
    except Exception:  # noqa: BLE001  a look that fails names nothing
        pass
    return found


def _try_lock(file: Any) -> tuple[str, BaseException | None]:
    """An exclusive advisory lock on `file`'s descriptor, never waited for: `("held", None)`,
    `("busy", None)` when another open of the file holds it (another process, or another
    session here), `("none", None)` where there is no `fcntl`, and `("unavailable", error)` when
    the lock failed for another reason (a file system without locking). `flock`, not
    `lockf`: a POSIX record lock is dropped when any descriptor of the file in this process is
    closed, and the torn-line check and the stream sender both open the file. Never raises."""
    if _fcntl is None:
        return "none", None
    try:
        _fcntl.flock(file.fileno(), _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        return "held", None
    except OSError as error:
        if isinstance(error, BlockingIOError) or error.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
            return "busy", None
        return "unavailable", error
    except Exception as error:  # noqa: BLE001  nothing here may stop a run
        return "unavailable", error


class JsonlSink:
    """One JSON object per captured step. Non-finite numbers are written as the strings
    "nan", "inf" and "-inf" so the file stays standard JSON.

    With `lock=True` (`init`'s default sink) the sink holds an exclusive advisory lock (`flock`)
    on its file until it is closed, taken without waiting. The file is opened for appending on
    purpose, so a run started again under its run ID appends to it, and the lock is what tells a
    second writer apart: a process (or a second session in this one) that finds the file locked
    writes `<name>.<pid>.jsonl` beside it instead (`records_file_name`, `writers_of`), and says so
    once. A lock that fails for another reason (a file system without locking) is no lock here:
    the sink writes its file unlocked and says so once. Where Python has no `fcntl` (Windows) the
    file is written unlocked and nothing is said. Opening never waits and never raises for any of
    this. `path` is the file written; `locked` whether the lock is held; `created` whether this
    sink made the file; `other_writer` the file another writer holds when this sink writes a second
    writer's file beside it (None otherwise), which `flight.attach` reads: a second writer is never
    streamed. A sink made with the default `lock=False` takes no lock, as before.

    A file whose last line was left half written (the process that wrote it was killed in the
    middle of a step) is first given the newline that line lacks, so the first new step starts a
    line of its own and is read, by the stream sender and by a plain line-by-line reader. The
    fragment stays where it was, as a line that is not a whole JSON object: incomplete history
    that a reader skips. Nothing is removed or moved, so the file is only ever appended to and
    the stream sender's saved offset stays valid. A fragment that happens to be a whole object
    (the process died just before the newline) becomes a whole line again. With `lock=True` the
    newline is written only once the lock is held, so it never cuts a line another writer is
    still writing; a file written unlocked is repaired as before, and if another process is
    still writing that line, the newline cuts it in two and its step is lost.

    A path named in the gzip form (`<name>.jsonl.gz`, `records_suffix`) is written as gzip members, one
    for each `write` (more for one whose text passes `MEMBER_WRITE_BYTES`), each compressed at `level`
    in memory on the calling thread (the writer thread, for `init`'s sink) and appended by unbuffered
    writes, so a member is complete in the file when `write` returns. Nothing is repaired at opening:
    a member a killed job left cut short is passed over by every reader once a member follows it (the
    reading rule above `read_members`), so the file is only ever appended to here too."""

    def __init__(self, path: str | Path, *, lock: bool = False, level: int = GZIP_LEVEL) -> None:
        self.path = Path(path)
        self.locked = False
        self.other_writer: Path | None = None  # set when another writer holds `path` (`_take_lock`)
        # Set when another writer holds `path` and no file of this sink's own could be opened beside it,
        # so this sink writes `path` unlocked beside that writer (`_take_lock`); `flight.attach` then
        # streams nothing, as for `other_writer`.
        self.shared_with_another: bool = False
        self.compress = "gzip" if is_gzip_records(self.path) else None
        if self.compress is not None and not (isinstance(level, int) and not isinstance(level, bool)
                                              and 1 <= level <= 9):
            raise ValueError(f"level must be an integer from 1 to 9, got {level!r}")
        self.level = level
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.created = not self.path.exists()
        # Locked, the file is opened for reading too, so the torn-line checks read it through this
        # descriptor and no other is opened (`_descriptor_ends_torn`).
        self._mode = "a+" if lock and hasattr(os, "pread") else "a"
        self._file = self._open(self.path)
        self._failed = False  # the last write raised: the file may end in part of a line
        repair = True
        if lock:
            repair = self._take_lock()
        if repair and self.compress is None and self._ends_torn():
            self._file.write("\n")
            self._file.flush()

    def _open(self, path: Path) -> Any:
        """`path` opened for appending, and for reading too when locked; a file this process may
        write and not read is opened for appending alone, and read by its path (`_ends_torn`). The
        gzip form is opened in binary with no buffer (each member goes to the file as it is written)."""
        if self.compress is not None:
            return path.open("ab", buffering=0)
        if self._mode == "a+":
            try:
                return path.open("a+", encoding="utf-8")
            except PermissionError:
                self._mode = "a"
        return path.open("a", encoding="utf-8")

    def _ends_torn(self) -> bool:
        return _descriptor_ends_torn(self._file) if self._mode == "a+" else _ends_torn(self.path)

    def _take_lock(self) -> bool:
        """Lock the file, or move to a second writer's file of its own (`<name>.<pid>.jsonl`) when
        another writer holds it, and say what was done when it is not the plain case. Whether the
        torn-line repair may be made on the file now open: not on one another writer holds.
        Never raises: a failure here leaves the file open unlocked. One while another writer holds the
        file (opening a file of its own failed) also marks the sink `shared_with_another`."""
        busy = False
        try:
            state, error = _try_lock(self._file)
            if state == "held":
                self.locked = True
                return True
            if state == "none":
                return True
            if state == "unavailable":
                _say(f"tensorquill.init could not lock {self.path} ({_brief(error)}): the file system may not "
                     "support locks, so this session writes it unlocked, and another process writing the same run "
                     "ID and rank into it would not be noticed.", stacklevel=5)
                return True
            busy = True
            first = self.path
            suffix = records_suffix(first)
            second = first.with_name(records_stem(first) + f".{os.getpid()}{suffix}"
                                     if suffix else f"{first.name}.{os.getpid()}")
            created = not second.exists()
            file = self._open(second)
        except Exception as failure:  # noqa: BLE001  nothing here may stop a run
            if busy:
                # The first writer's file, written unlocked beside it: it must not be streamed a second time.
                self.shared_with_another = True
                _say(f"tensorquill.init found {self.path} held by another writer of the same run ID and rank and "
                     f"could not open a file of its own beside it ({_brief(failure)}), so this session writes "
                     f"{self.path.name} unlocked, beside that writer: two processes are writing one rank's file. "
                     "Give each process its own rank or its own run_id=.", stacklevel=5)
                return False
            _say(f"tensorquill.init could not take {self.path}'s lock or open a file of its own beside it "
                 f"({_brief(failure)}), so this session writes {self.path.name} unlocked.", stacklevel=5)
            return False
        self._file.close()
        self._file, self.path, self.created = file, second, created
        self.other_writer = first
        state, error = _try_lock(file)
        self.locked = state == "held"
        if state == "busy":  # a third writer of this run ID and rank in this one process
            _say(f"tensorquill.init found {first.name} and {second.name} both held by other writers of the same "
                 f"run ID and rank (the second by another session in this process), so this session writes "
                 f"{second.name} unlocked beside the session there. Give each session its own run_id=.",
                 stacklevel=5)
            return False
        _say(f"tensorquill.init found {first} held by another writer of the same run ID and rank, so this "
             f"process writes {second.name} beside it: two processes are writing one rank, and the readers say so. "
             "Give each process its own rank (start it under torchrun or srun, or set RANK and WORLD_SIZE) or its "
             "own run_id=.", stacklevel=5)
        return True

    def write(self, records: list[dict[str, Any]]) -> None:
        """Write `records`, one line each, and flush. A write that raises (a full disk, a file-size
        limit, a value JSON cannot hold) may leave part of a line in the file. The next write on
        this sink first flushes what Python kept of it, which may complete that line, and then, if
        the file still ends in part of a line, starts a line of its own: so only the records of the
        write that raised can be lost, never those of a write that returned. Before (lane AD4,
        measured with a file-size limit), a record larger than Python's 8 KiB buffer lost its unwritten
        rest at the failure, and the next record written was appended onto the fragment: a write
        that returned, whose record no reader could read.

        In the gzip form the records' text is made into members first, then each member is written
        whole (a short write is followed by the rest); a write that raises may leave part of a member,
        which the next member written passes over for every reader (a cut member)."""
        if self.compress is not None:
            text = b"".join(json.dumps(_finite(record), separators=(",", ":"), allow_nan=False).encode("utf-8")
                            + b"\n" for record in records)
            for member in gzip_members(text, self.level):
                view = memoryview(member)
                while view:
                    written = self._file.write(view)
                    if not written:
                        raise OSError(errno.EIO, f"{self.path}: a write took no byte")
                    view = view[written:]
            return
        if self._failed:
            self._file.flush()
            if self._ends_torn():
                self._file.write("\n")
            self._failed = False
        try:
            for record in records:
                self._file.write(json.dumps(_finite(record), separators=(",", ":"), allow_nan=False) + "\n")
            self._file.flush()
        except BaseException:
            self._failed = True
            raise

    def close(self) -> None:
        self._file.close()


# --- The end marker ----------------------------------------------------------------------
#
# A `.jsonl` file looks the same whether its job is still writing, was killed, or finished.
# `Session.close` leaves `<file>.end.json` beside it once the file is closed and complete, so a
# reader can tell a run that closed from one that stopped. It is a file of its own, not a line
# in the records: the stream sender and every reader of the records read each line as a step.
# A session that opens the file removes it first (a run started again under its run ID appends
# to the same file), and the marker holds the file's size at close, so a marker that a later
# process left behind is not taken for this file's end either. As in MLflow and W&B, a session
# closed by an exception (`with session:`) says so: `outcome` is "raised", with the type.

END_SUFFIX = ".end.json"
END_MARKER = "tensorquill_run_end"


def records_file_of(sink: Any, *, say: bool = False) -> Path | None:
    """The records file `sink` writes, read from its `path` attribute, or None for a sink without one.
    The capture path reads a sink's file through this alone (the end marker, the rank settings file,
    the run manifest), so a caller's sink is judged by one rule. None for a sink with no `path` or a
    `path` of None (a `MemorySink`), and for a `path` that is no file's: one `pathlib.Path` does not
    take (an int, bytes, any other object, an `os.PathLike` whose `__fspath__` raises or gives bytes),
    one whose reading raises, or one with no file name (`""`, `"."`, `"/"`), beside which no end
    marker can be put. A sink given None is taken as one with no records file: nothing is written
    beside it, and its records still go to its `write` (wave AS, lane AS-7).

    With `say`, a `path` that is set and is no file's is said once, by its type and why (`init`
    asks, so each session says it once, on every rank); a sink with no `path` or a `path` of None
    is not, since having no file is what such a sink is. Never raises, also under `python -W error`
    (`manifest._say`)."""
    try:
        given = getattr(sink, "path", None)
    except Exception as error:  # noqa: BLE001  a `path` property that raises
        given, found, why = None, None, f"reading it raised {_brief(error)}"
    else:
        if given is None:
            return None
        found, why = _as_records_file(given)
    if found is not None:
        return found
    if say:
        try:
            kind = "" if given is None else f" ({type(given).__name__})"
            _say(f"tensorquill.init: the sink's path{kind} is not a records file ({why}), so this session takes "
                 f"{type(sink).__name__} as a sink with no records file, as one with no path: no end marker, rank "
                 "settings file or run manifest is written for it, and its records still go to its write().",
                 stacklevel=3)
        except Exception:  # noqa: BLE001  nothing here may stop a run
            pass
    return None


def _as_records_file(given: Any) -> tuple[Path | None, str]:
    """`given` as a records file's path, or None with why it is not one. Never raises."""
    try:
        found = Path(given)
    except TypeError:
        return None, f"pathlib.Path takes a str or an os.PathLike that gives one, not {type(given).__name__}"
    except Exception as error:  # noqa: BLE001  an `__fspath__` that raises
        return None, f"reading it as a path raised {_brief(error)}"
    try:
        if not found.name:
            return None, f"{given if isinstance(given, str) else str(found)!r} has no file name"
    except Exception as error:  # noqa: BLE001
        return None, f"reading it as a path raised {_brief(error)}"
    return found, ""


def end_marker_path(records_file: str | Path) -> Path:
    """`<name>.end.json` beside `<name>.jsonl` (or `<name>.jsonl.gz`: `records_stem`)."""
    return beside_records(records_file, END_SUFFIX)


def clear_end_marker(records_file: str | Path) -> None:
    """Called as a session opens the file: from now on the file is being written again. Removes the
    end marker and the stop notice (`stop_notice_path`), each on its own. Never raises: a
    `records_file` that is no file's path (`records_file_of`) has neither to remove."""
    for path_of in (end_marker_path, stop_notice_path):
        try:
            path_of(records_file).unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass  # one that cannot be removed is caught by its size: the file grows past it


def write_end_marker(
    records_file: str | Path, *, run_id: Any, rank: Any, attempt: Any, exception: BaseException | None = None,
) -> bool:
    """Write the marker by a temporary file and a rename, after the file is closed. Never raises:
    a run that finished is not failed for want of its marker, which then reads as not closed.
    The failure is said by `manifest._say` (lane Z6, L23), so under `python -W error` it is
    logged on the `tensorquill` logger rather than raised and lost; a scratch file the failed
    write or rename left is removed, and a removal that fails is let be."""
    path: Any = records_file  # what the warning names if the path itself cannot be made
    scratch: Path | None = None
    try:
        records = Path(records_file)
        path = end_marker_path(records)
        document = {
            "marker": END_MARKER,
            "version": 1,
            "run_id": run_id,
            "rank": rank,
            "attempt": attempt,
            "closed_at": time.time(),
            "records_bytes": records.stat().st_size,
            "outcome": "closed" if exception is None else "raised",
            **({"exception": type(exception).__name__} if exception is not None else {}),
        }
        scratch = process_scratch_path(path)
        scratch.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        keep_private(scratch)
        os.replace(scratch, path)
        return True
    except Exception as error:  # noqa: BLE001  nothing here may fail a finished run
        _remove_scratch(scratch)
        # Three frames up, as before: this function, `Session.close`, the caller of `close`.
        _say(f"tensorquill could not write the end marker {path} ({error}); the run reads as not closed.",
             stacklevel=3)
        return False


# --- Whose turn a records file is (in this process) ---------------------------------------------
#
# The stop notice and the beat file are written from threads that a bounded join can leave behind
# (`Session.close`, `BeatFile.close`). Such a late write must not land after a newer session of
# this process has taken the file again: an old stop notice would come back beside the new
# session's records, an old attempt's beat would overwrite the new one's. A session takes its
# records file's turn as it opens it (`take_turn`, with its attempt), and each of those writes
# checks, just before its rename, that the turn is still its attempt's (`_write_beside`); one that
# is not is dropped, its scratch file removed. What remains: the moment between that check and the
# rename (no lock is held across the rename, which may hang on the disk that stopped capture, and a
# new session would then wait on it), and any other process's session, which this one cannot see.

_turns: dict[str, Any] = {}
_turns_lock = threading.Lock()


def _turn_key(records_file: str | Path) -> str | None:
    try:
        return os.path.realpath(os.fspath(records_file))
    except Exception:  # noqa: BLE001
        return None


def take_turn(records_file: str | Path, attempt: Any) -> None:
    """The session of `attempt` writes `records_file` from now on, in this process. Never raises."""
    key = _turn_key(records_file)
    if key is not None:
        with _turns_lock:
            _turns[key] = attempt


def is_turn_of(records_file: str | Path, attempt: Any) -> bool:
    """Whether a write of `attempt`'s session beside `records_file` may still land: no session of this
    process took the file (a reader, a test, another tool), or the one that last took it is `attempt`'s."""
    key = _turn_key(records_file)
    with _turns_lock:
        held = _turns.get(key, attempt) if key is not None else attempt
    return held == attempt


class LateWrite(Exception):
    """A write beside a records file whose turn another session of this process has taken (`take_turn`)."""


def _write_beside(path: Path, document: dict[str, Any], *, turn: tuple[Any, Any] | None = None) -> None:
    """`document` as JSON at `path`, by a temporary file beside it and a rename, so a reader finds
    the old file or the new one and never a part of one. With `turn` (the records file and the
    writer's attempt), the rename is made only while it is that attempt's turn (`is_turn_of`, checked
    just before it); otherwise `LateWrite` is raised and nothing lands. Raises what the write or the
    rename raised, with the scratch file removed. Never makes a folder: a folder that is gone is a
    failure here, not something to make again."""
    scratch = thread_scratch_path(path)
    try:
        scratch.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        keep_private(scratch)
        if turn is not None and not is_turn_of(*turn):
            raise LateWrite(f"{path.name}: another session of this process has taken {Path(turn[0]).name}")
        os.replace(scratch, path)
    except BaseException:
        _remove_scratch(scratch)
        raise


# --- The stop notice (WAVE_AS_CONTRACT.md section 5.1, the owner's Q7 a) -------------------
#
# A session whose capture stopped (`capture.Session._stop`: the sink failed, the writer fell a
# full queue behind, a flush raised, or the writer had not finished at close) leaves no end
# marker, so a reader cannot tell its file from a killed job's. At `close()` it leaves
# `<stem>.stop.json` beside the records file instead, with the stop's reason and step, written
# as the end marker is. It is written by `Session.close`, never at the stop itself, which runs on
# the training thread. A session that opens the file removes it (`clear_end_marker`), and it
# holds the file's size, so a notice that the file has grown past is no notice.

STOP_SUFFIX = ".stop.json"
STOP_MARKER = "tensorquill_capture_stopped"


def _stem(path: Path) -> str:
    return records_stem(path)


def stop_notice_path(records_file: str | Path) -> Path:
    """`<name>.stop.json` beside `<name>.jsonl`; `<run_id>.rank<N>.<pid>.stop.json` for a second writer's."""
    path = Path(records_file)
    return path.with_name(_stem(path) + STOP_SUFFIX)


def write_stop_notice(
    records_file: str | Path, *, run_id: Any, rank: Any, attempt: Any, reason: Any, step: Any,
) -> bool:
    """Leave the stop notice beside `records_file`: `{"marker", "version", "run_id", "rank",
    "attempt", "reason", "step", "records_bytes"}`, with `reason` the stop's short word and `step`
    the last step committed before it, or None when none was (step 0 is a step). Whether it was
    written. Never raises: a failure is said on stderr (never as a warning: see below), and the file
    then reads as cut off, which is less than it is, never more. A notice whose session no longer has
    the file's turn in this process (`take_turn`) is not written, and False is returned."""
    path: Any = records_file
    try:
        records = Path(records_file)
        path = stop_notice_path(records)
        whole = isinstance(step, int) and not isinstance(step, bool) and step >= 0
        document = {
            "marker": STOP_MARKER,
            "version": 1,
            "run_id": run_id,
            "rank": rank,
            "attempt": attempt,
            "reason": str(reason)[:STOP_REASON_CHARS] if reason else "unknown",
            "step": int(step) if whole else None,
            "records_bytes": records.stat().st_size,
        }
        _write_beside(path, document, turn=(records, attempt))
        return True
    except LateWrite:
        return False  # a newer session of this process has the file: this notice is not its to write
    except Exception as error:  # noqa: BLE001  nothing here may fail a run
        # On stderr, never a warning: this runs on the writer's thread or one of close()'s own, where a
        # warning would land in whatever `catch_warnings` the training thread has open. Once: a session
        # writes its notice once.
        try:
            print(f"tensorquill: could not write the stop notice {path} ({type(error).__name__}: {error}); the run "
                  "reads as cut off.", file=sys.stderr)
        except Exception:  # noqa: BLE001  a closed stderr is not the run's failure
            pass
        return False


# The most characters of a stop's reason that are written, read and printed: the writer's cap, and the server's
# (`CAPTURE_REASON_CHARS` in server/src/watchdog.rs).
STOP_REASON_CHARS = 40


def _last_stored_step(records: Path) -> int | None:
    """The step of the last whole record of a plain `.jsonl` file, read from its last 64 KiB, or None (a gzip file, no
    whole record there, or one that cannot be read). Never raises."""
    try:
        if records.name.endswith(".gz"):
            return None
        with records.open("rb") as file:
            size = file.seek(0, 2)
            file.seek(max(0, size - 65536))
            tail = file.read()
        for line in reversed(tail.split(b"\n")):
            try:
                record = _json_loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict) or is_scalar_record(record):
                continue  # a scalar-only record (the readers' test) is never a training step
            step = record.get("step")
            if isinstance(step, int) and not isinstance(step, bool) and step >= 0:
                return step
    except Exception:  # noqa: BLE001  not known, never a failure
        return None
    return None


def _read_stop_notice(records: Path) -> dict[str, Any] | None:
    """The stop notice beside `records` as `read_end_marker` gives it, or None when there is none
    that holds: no file, one that cannot be read or is not one TensorQuill wrote, or one whose
    `records_bytes` is not the file's size now (the file was written after it). Never raises."""
    try:
        document = _json_loads(stop_notice_path(records).read_text(encoding="utf-8"))
        size = document.get("records_bytes") if isinstance(document, dict) else None
        if (not isinstance(document, dict) or document.get("marker") != STOP_MARKER
                or not isinstance(size, int) or isinstance(size, bool) or records.stat().st_size != size):
            return None
    except Exception:  # noqa: BLE001  no notice that holds: the end marker decides, as before
        return None
    reason = document.get("reason")
    reason = reason[:STOP_REASON_CHARS] if isinstance(reason, str) and reason else "unknown"
    step = document.get("step")
    found: dict[str, Any] = {"state": "capture_stopped", "reason": reason}
    # A notice with no `step` key says nothing of the step: the writer always writes the key, null when no step was
    # committed (Dec 4, 2026: a notice without it read "before any step" over a file holding steps).
    if "step" in document and (step is None or (isinstance(step, int) and not isinstance(step, bool) and step >= 0)):
        found["step"] = step
        at = f"after step {step}" if step is not None else "before any step was committed"
    else:
        # A step the notice holds that is not one, or none at all (Dec 4, 2026: it read as "before any step"): not read,
        # and the file's last stored step is said instead, where it can be read.
        found["step_not_read"] = True
        last = _last_stored_step(records)
        if last is not None:
            found["last_stored_step"] = last
        at = ("its step not readable from the stop notice"
              + (f"; the file's last stored step is {last}" if last is not None else ""))
    found["detail"] = (f"capture stopped while training went on ({reason}, {at}): {records.name} holds the steps before "
                       "the stop, and the run is not known to have finished")
    if document.get("attempt") is not None:
        found["attempt"] = document["attempt"]
    return found


def _remove_scratch(scratch: Path | None) -> None:
    """Remove a scratch file a failed write or rename left behind. Never raises."""
    if scratch is None:
        return
    try:
        scratch.unlink(missing_ok=True)
    except Exception:  # noqa: BLE001  a scratch file that stays is untidy, never a failure
        pass


def read_end_marker(records_file: str | Path) -> dict[str, Any]:
    """Whether the session that wrote `records_file` closed it: `{"state": ...}` with

    - `closed`: a marker matches the file (`outcome` "closed", or "raised" with `exception`
      when the session was closed by an exception), with `closed_at` and `attempt`;
    - `not_closed`: no marker. The job may still be running, or was killed, or never called
      `close()`, or wrote the file before markers existed: this cannot tell which;
    - `written_after_close`: a marker is there and the file is larger than when it was written,
      so something wrote to it after the close (a process that did not remove the marker);
    - `unreadable`: a marker that is not one, read as no marker; or a marker whose records file
      cannot be read (it was deleted or moved), so nothing says the file is the one that closed;
    - `capture_stopped`: a stop notice (`write_stop_notice`) matches the file, with `reason`, `step`
      (None: stopped before any step was committed) and `attempt`. Read before the end marker: a
      file with both reads `capture_stopped`, less than the run may be, never more. A notice the
      file has grown past, or one that is not one TensorQuill wrote, is no notice, and the end
      marker is read as if it were not there.
    Every state but `closed` means "not known to have finished"; each has a `detail`."""
    records = Path(records_file)
    stopped = _read_stop_notice(records)
    if stopped is not None:
        return stopped
    path = end_marker_path(records)
    try:
        document = _json_loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"state": "not_closed", "detail": (
            "no end marker beside the file: the job may still be running, or it was killed or never called"
            " session.close() (or wrote this file before end markers existed); these look the same here")}
    except (OSError, ValueError) as error:
        return {"state": "unreadable", "path": str(path), "detail": f"the end marker cannot be read ({error}), so the"
                " run is not known to have closed"}
    size = document.get("records_bytes") if isinstance(document, dict) else None
    if (not isinstance(document, dict) or document.get("marker") != END_MARKER
            or not isinstance(size, int) or isinstance(size, bool)):
        return {"state": "unreadable", "path": str(path),
                "detail": "the end marker is not one TensorQuill wrote, so the run is not known to have closed"}
    try:
        now = records.stat().st_size
    except OSError as error:
        return {"state": "unreadable", "path": str(records), "detail": f"an end marker is there but {records.name}"
                f" cannot be read ({error}), so the run is not known to have closed"}
    if now != size:
        return {"state": "written_after_close", "path": str(path), "records_bytes": size, "now_bytes": now,
                "detail": f"{records.name} was closed at {size:,} bytes and is {now:,} now: written after the close,"
                          " so the run is not known to have finished"}
    found: dict[str, Any] = {"state": "closed", "outcome": document.get("outcome", "closed")}
    for key in ("exception", "closed_at", "attempt"):
        if document.get(key) is not None:
            found[key] = document[key]
    return found
