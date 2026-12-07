"""The local records file as the sender reads it, and the offset file beside it.

`read_units` (and `read_batch`, `read_lines`) reads whole units of the file from a byte offset, a line or a gzip
member, with each unit's place; `parse_lines` turns lines into records; `record_sha256`, `first_unit_id` and
`source_id_of` are the hash and the file identity the upload proof carries; `offset_path`, `read_binding`,
`read_offset`, `write_offset` and `file_identity` keep how far the server confirmed the file, and for which store,
run, rank and bytes. Moved out of `flight.py`, which still exports every name defined here.

Imports no other module of the sender (`flight.py` and the `flight_*.py` modules), and no optional package.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, NamedTuple

from .jsontext import loads as _json_loads
from .manifest import thread_scratch_path
from .sink import beside_records, is_gzip_records, is_records_path, read_members


# --- The local file and its offset ----------------------------------------------------


def offset_path(jsonl_path: str | Path) -> Path:
    """`<run_id>.rank<rank>.jsonl` -> `<run_id>.rank<rank>.offset`; the gzip form's
    `<run_id>.rank<rank>.jsonl.gz` -> the same `<run_id>.rank<rank>.offset` (one stem for both forms,
    `sink.records_stem`). Another name has its last suffix replaced, as before."""
    if is_records_path(jsonl_path):
        return beside_records(jsonl_path, ".offset")
    return Path(jsonl_path).with_suffix(".offset")


# The offset file says how many bytes of the local file the server stored, and also which
# server (its address, the run and the rank) and which file: a digest of the file's first bytes
# and of the bytes just before the offset. An append-only file never changes those bytes, so a
# sender resumes at the offset only when the server's store (see below), the run, the rank and both digests
# match;
# anything else (another server, a file deleted and written again, a file rewritten in place,
# a file shorter than the offset, an offset file that names no server) sends the file again
# from its start, which is safe because the server drops the steps it already has. The file's
# inode is not part of it: a copy of the same bytes resumes, which is right, and a new file under
# the same inode is told apart by its bytes.
#
# Which store it is (L3). A server that names its store returns `store_id` with each ack
# (`{"end_byte_offset": N, "store_id": "..."}`), and the offset file keeps it. The saved offset is
# then bound to the store, not to the address: before a stream reuses a saved offset its first
# message is an empty batch, and the answer to it names the store. The same store reached at
# another address resumes; another store (wiped or replaced behind the same address), or an offset
# saved before the server named its store, sends the file again from its start, said once per
# sender.
# W&B asks the server for its record of the run before it resumes a file stream
# (`wandb/core/internal/runbranch/resume.go`, `processAllOffsets`); the empty first batch is how
# this sender asks, with nothing but the ack the server already sends.
OFFSET_VERSION = 2
HEAD_BYTES = 64 * 1024
# The longest line of a plain records file the sender reads: no longer one fits the server's largest message
# (`MAX_MESSAGE_BYTES` in server/src/server.rs, 64 MiB), so the sender waits at it as at a line with no newline yet.
LINE_BYTES_CAP = 64 * 1024 * 1024
TAIL_BYTES = 4 * 1024


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _windows(path: Path, offset: int) -> tuple[bytes, bytes]:
    """`path`'s first `min(offset, HEAD_BYTES)` bytes and the `TAIL_BYTES` before `offset`.
    Raises OSError, or ValueError when the file is shorter than `offset`."""
    with open(path, "rb") as file:
        head = file.read(min(offset, HEAD_BYTES))
        start = max(0, offset - TAIL_BYTES)
        file.seek(start)
        tail = file.read(offset - start)
    if len(tail) != offset - start or len(head) != min(offset, HEAD_BYTES):
        raise ValueError(f"{path.name} is shorter than {offset} bytes")
    return head, tail


def file_identity(path: Path, offset: int) -> dict[str, str]:
    """What the offset file keeps of `path` at `offset`: the digests of its first bytes and of
    the bytes just before the offset."""
    head, tail = _windows(path, offset)
    return {"head": _digest(head), "tail": _digest(tail)}


def read_binding(path: Path) -> dict[str, Any]:
    """The offset file as written by `write_offset`: `{"offset": int, ...}`, with the
    destination and file identity when it has them. `{"offset": 0}` when there is none."""
    try:
        text = path.read_text(encoding="ascii").strip()
    except (OSError, ValueError):
        return {"offset": 0}
    try:
        document = _json_loads(text)
    except ValueError:
        return {"offset": 0}
    offset = document.get("offset") if isinstance(document, dict) else None
    if isinstance(offset, int) and not isinstance(offset, bool) and offset >= 0:
        return document
    return {"offset": 0}


def _store_of(document: Mapping[str, Any]) -> str | None:
    """The store ID that an ack or an offset file names: a non-empty string, else None."""
    store_id = document.get("store_id")
    return store_id if isinstance(store_id, str) and store_id else None


def _left_out_of(document: Mapping[str, Any]) -> int:
    """The lines of the run left out before the offset, as an offset file keeps them
    (`FlightSender.left_out_lines`): an integer of 0 or more, else 0 (a file written before the key)."""
    value = document.get("left_out", 0)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _refused_of(document: Mapping[str, Any]) -> int:
    """The batches refused for good before the offset, as an offset file keeps them (`FlightSender.refused_in_file`):
    an integer of 0 or more, else 0 (a file written before the key)."""
    value = document.get("refused", 0)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _verdicts_of(document: Mapping[str, Any]) -> dict[str, int]:
    """The records answered with a verdict other than stored or replayed before the offset, by kind, as an offset
    file keeps them (`FlightSender.verdicts_in_file`): the kinds with an integer above 0, else none (a file written
    before the key)."""
    value = document.get("verdicts")
    if not isinstance(value, dict):
        return {}
    return {kind: n for kind, n in value.items() if isinstance(kind, str) and kind not in ("stored", "replayed")
            and isinstance(n, int) and not isinstance(n, bool) and n > 0}


def _count_of(document: Mapping[str, Any], key: str) -> int:
    """An integer of 0 or more an offset file keeps under `key` (`rows`, `accounted`), else 0."""
    value = document.get(key, 0)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _source_of(document: Mapping[str, Any]) -> str | None:
    """The source ID an offset file keeps: 64 lowercase hex digits, else None."""
    value = document.get("source_id")
    if isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value):
        return value
    return None


def read_offset(path: Path) -> int:
    return read_binding(path)["offset"]


def write_offset(path: Path, offset: int, binding: Mapping[str, Any] | None = None) -> None:
    """Write and rename, so a crash leaves either the old offset or the new one. The scratch
    file is named for this process and thread, so two writers in one directory (a live sender
    and a `send_file` of the same file, say) never write into each other's scratch file.
    Without `binding` the offset names no server and no file, and a sender reading it starts
    again from the start of the file."""
    text = json.dumps({"version": OFFSET_VERSION, "offset": offset, **(binding or {})})
    tmp = thread_scratch_path(path)
    try:
        tmp.write_text(text + "\n", encoding="ascii")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def read_lines(path: Path, offset: int, max_lines: int, max_bytes: int) -> tuple[list[bytes], int]:
    """Up to `max_lines` complete lines starting at byte `offset`, and the offset just after
    them. A trailing line with no newline yet is never returned: the writer may still be in
    the middle of it. One line longer than `max_bytes` is returned alone, and one longer than `LINE_BYTES_CAP` never.

    A `.jsonl.gz` file is read a whole member at a time (`read_batch`): the offset counts the file's
    bytes and is always a member's start, so `max_lines` and `max_bytes` are reached at the end of
    the member that reaches them, and a member still being written is no new line yet."""
    return read_batch(path, offset, max_lines, max_bytes)[:2]


def read_batch(path: Path, offset: int, max_lines: int, max_bytes: int) -> tuple[list[bytes], int, bytes]:
    """`read_lines`, and the file's bytes those lines were read from, `[offset, end)`: the lines and
    their newlines for a plain file, the members' own (compressed) bytes for a `.jsonl.gz` file, which
    the offset file's identity windows are taken over (`FlightSender._sent`). A gzip member cut short
    is passed over once a member follows it, as one line that is not JSON (`sink.CUT_LINE`): the
    sender skips and counts it as it does a torn line (`skipped_lines`). `read_units`'s lines, joined."""
    units, end, raw = read_units(path, offset, max_lines, max_bytes)
    return [line for unit in units for line in unit.lines], end, raw


class Unit(NamedTuple):
    """One unit of a records file as the upload proof places it: a plain file's line (its byte range, newline
    included, and the line without it) or a gzip file's member (its range in the file's compressed bytes and the
    lines of its text, without their newlines). A cut member (`sink.CUT_LINE`'s bytes, from its start to the next
    complete member) is a unit of one line that is not JSON, `cut`."""

    start: int
    end: int
    lines: list[bytes]
    cut: bool = False


def read_units(path: Path, offset: int, max_lines: int, max_bytes: int) -> tuple[list[Unit], int, bytes]:
    """`read_batch`'s read as units (`Unit`), in the file's order from `offset`, the offset after them and the
    file's bytes `[offset, end)`: the units tile that range. A plain file's units are its complete lines, a gzip
    file's its members as `sink.read_members` reads them (a member cut short and passed over is a unit of its own)."""
    if is_gzip_records(path):
        found: list[tuple[int, int, bytes, bool]] = []
        try:
            with open(path, "rb") as file:
                got = read_members(file, offset, os.fstat(file.fileno()).st_size, most_bytes=max_bytes,
                                   most_lines=max_lines, units=found)
                if got.end <= offset:
                    return [], offset, b""
                file.seek(offset)
                raw = file.read(got.end - offset)
        except OSError:
            return [], offset, b""
        if len(raw) != got.end - offset:
            return [], offset, b""
        return [Unit(start, end, text.split(b"\n")[:-1], cut) for start, end, text, cut in found], got.end, raw
    lines, end = _read_plain_lines(path, offset, max_lines, max_bytes)
    units, at = [], offset
    for line in lines:
        units.append(Unit(at, at + len(line) + 1, [line]))
        at += len(line) + 1
    return units, end, b"".join(line + b"\n" for line in lines)


def unit_places(units: Iterable[Unit]) -> list[tuple[int, int, int, int, bytes]]:
    """Each line of `units` with its place: `(start, end, line, lines, the line's bytes)`, `line` its index in its
    unit and `lines` the unit's count of lines."""
    return [(unit.start, unit.end, index, len(unit.lines), line)
            for unit in units for index, line in enumerate(unit.lines)]


def record_sha256(line: bytes) -> bytes:
    """A record's hash in the upload proof: SHA-256 over its line's bytes without the final newline."""
    return hashlib.sha256(line[:-1] if line.endswith(b"\n") else line).digest()


def first_unit_id(units: list[Unit], raw: bytes, start: int) -> str | None:
    """The source ID (hex SHA-256 of the file's first unit: its first line with the newline, or its first member's
    bytes) when `units` and their bytes `raw` begin at the file's start, else None."""
    if start != 0 or not units or units[0].start != 0 or len(raw) < units[0].end:
        return None
    return _digest(raw[:units[0].end])


def source_id_of(path: str | Path) -> str | None:
    """The source ID of the records file at `path` (see `first_unit_id`), read from the file: None while it has no
    complete first unit, or when it cannot be read."""
    path = Path(path)
    try:
        if is_gzip_records(path):
            found: list[tuple[int, int, bytes, bool]] = []
            with open(path, "rb") as file:
                read_members(file, 0, os.fstat(file.fileno()).st_size, most_bytes=1, most_lines=1, units=found)
                if not found:
                    return None
                file.seek(0)
                first = file.read(found[0][1])
            return _digest(first) if len(first) == found[0][1] else None
        digest = hashlib.sha256()
        with open(path, "rb") as file:
            while True:
                block = file.read(1 << 20)
                if not block:
                    return None  # no complete first line yet
                cut = block.find(b"\n")
                if cut >= 0:
                    digest.update(block[: cut + 1])
                    return digest.hexdigest()
                digest.update(block)
    except OSError:
        return None


def _source_in(head: bytes, gzip: bool) -> str | None:
    """The source ID when the file's first bytes `head` (the identity window the offset file's `head` digest is
    taken over) hold the whole first unit, else None. For a gzip file only a first member that is complete there:
    where a cut member's end falls is decided by the members after it, which the window may not hold whole."""
    if not head:
        return None
    if not gzip:
        cut = head.find(b"\n")
        return _digest(head[: cut + 1]) if cut >= 0 else None
    import io

    found: list[tuple[int, int, bytes, bool]] = []
    try:
        read_members(io.BytesIO(head), 0, len(head), most_bytes=1, most_lines=1, units=found)
    except Exception:  # noqa: BLE001  the file is read instead
        return None
    if not found or found[0][3]:
        return None
    return _digest(head[: found[0][1]])


def _read_plain_lines(path: Path, offset: int, max_lines: int, max_bytes: int) -> tuple[list[bytes], int]:
    """`read_lines` of a plain `.jsonl` file."""
    try:
        with open(path, "rb") as file:
            file.seek(offset)
            data = file.read(max_bytes)
            if b"\n" not in data:
                if len(data) < max_bytes:
                    return [], offset
                more = file.read(max(0, LINE_BYTES_CAP - len(data)))  # a line past max_bytes: read through its newline
                cut = more.find(b"\n")
                if cut < 0:
                    return [], offset  # no newline yet, or a line too long to send: waited at, never read whole
                data += more[: cut + 1]
    except OSError:
        return [], offset
    lines = data.split(b"\n")[:-1][:max_lines]  # the last piece is the incomplete tail
    return lines, offset + sum(len(line) + 1 for line in lines)


def parse_lines(
    lines: Iterable[bytes], run_id: str, places: list[int] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """The step records among `lines`, and how many lines were skipped. A line is skipped
    when it is not a JSON object of this run: for example what a killed process left before the
    next process appended to the same file. `places`, when given, gets the index in `lines` of
    each record returned.

    Whether a record's `step` is valid is `rows_to_send`'s to decide, by `identity.check` (wave AG):
    before, a line of this run whose `step` was not an integer was skipped here, and nothing said."""
    records: list[dict[str, Any]] = []
    skipped = 0
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = _json_loads(line)
            ok = isinstance(record, dict) and record.get("run_id") == run_id
        except ValueError:
            ok = False
        if ok:
            records.append(record)
            if places is not None:
                places.append(index)
        else:
            skipped += 1
    return records, skipped
