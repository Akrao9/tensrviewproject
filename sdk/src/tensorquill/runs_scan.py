"""A records file read without parsing every line: its first record (`_first_record`), its last megabyte
(`_tail_from`, `_tail_parts`; of a `.jsonl.gz` file, its whole members there), its last record (`_last_record`), and
the scan of the part before the last megabyte for the ranks, runs and attempts its lines name, read from each line's
start (`_scan_file`, L21; the comment above `_JSON_STRING` says how, and what it costs). Within one process a file
that only grew is scanned from where the last scan stopped (`_SCANNED`).

Divided out of `runs.py` on Dec 6, 2026, moved without a change: `tensorquill.runs` still gives every name
defined here. `_scan_file` looks up `_scan_lines` here, so a
test that replaces it replaces it in this module.

Imports: the standard library and, of the package, `jsontext`, `identity` and `sink`, and `evidence` inside
`_scan_block`. It must not import `runs` or another `runs_*` module, which import it, nor `evidence` at its top:
`evidence` imports `runs` at its top.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Mapping

from .jsontext import loads as _json_loads
from .identity import is_scalar_record
from .sink import is_gzip_records, read_members


_TAIL_BYTES = 1 << 20  # the most of a `.jsonl` file's end read for its last step
_HEAD_BYTES = 1 << 20


def _first_record(path: Path) -> dict[str, Any] | None:
    """The first line of a `.jsonl` file, when it is whole and within the first megabyte (of a
    `.jsonl.gz` file, the first line of its first member when that member is complete, `sink.read_members`;
    None when the file begins with a cut member, as for a plain file whose first line is torn)."""
    try:
        with path.open("rb") as file:
            if is_gzip_records(path):
                got = read_members(file, 0, os.fstat(file.fileno()).st_size, most_lines=1)
                end = got.data.find(b"\n")
                line = got.data[: end + 1] if 0 <= end < _HEAD_BYTES else b""
            else:
                line = file.readline(_HEAD_BYTES)
    except OSError:
        return None
    if not line.endswith(b"\n"):
        return None
    try:
        found = _json_loads(line)
    except ValueError:
        return None
    return found if isinstance(found, dict) else None


def _tail(path: Path) -> tuple[list[bytes], bool]:
    """The whole lines of a `.jsonl` file's last megabyte, last line last, and whether that is
    the whole file (no line before them is left unread)."""
    lines, whole, _ = _tail_from(path)
    return lines, whole


def _member_starts(file: Any, size: int) -> list[tuple[int, int]] | None:
    """Each member of a gzip records file as `(start, length of its text)`, walked by the sink's fixed
    headers alone (`sink.gzip_member`: the member's length in its header, the text's in its trailer),
    with no member decompressed: two reads of a few bytes a member. None when a member there is not
    one the sink wrote, or the headers do not lead from one member to the next (a cut member): the
    file is then read whole. A last member the file ends inside is left out."""
    starts: list[tuple[int, int]] = []
    at = 0
    while at < size:
        file.seek(at)
        header = file.read(20)
        if len(header) < 20 or header[:4] != b"\x1f\x8b\x08\x04" or header[10:16] != b"\x08\x00TQ\x04\x00":
            return None
        length = int.from_bytes(header[16:20], "little")
        if length < 30:
            return None
        if at + length > size:
            return starts
        file.seek(at + length - 4)
        starts.append((at, int.from_bytes(file.read(4), "little")))
        at += length
    return starts


def _gzip_tail_from(path: Path) -> tuple[list[bytes], bool, int]:
    """`_tail_from` of a `.jsonl.gz` file: the lines of its last members whose text makes at least the
    last megabyte, read whole (`sink.read_members`), and the byte where the first of them starts (a
    member's start: every line before it is in the members the tail leaves out). A file whose members
    cannot be walked by their headers (`_member_starts`) is read whole."""
    try:
        size = path.stat().st_size
        with path.open("rb") as file:
            starts = _member_starts(file, size)
            at = 0
            if starts:
                text = 0
                for start, length in reversed(starts):
                    at = start
                    text += length
                    if text >= _TAIL_BYTES:
                        break
            got = read_members(file, at, size, final=True)
    except OSError:
        return [], False, 0
    return got.data.splitlines(keepends=False), at == 0, at


def _tail_from(path: Path) -> tuple[list[bytes], bool, int]:
    """`_tail`, and the byte where its first line starts: every line that starts before it is
    in the part of the file the last megabyte leaves out."""
    return _tail_parts(path)[:3]


def _tail_parts(path: Path) -> tuple[list[bytes], bool, int, bytes]:
    """`_tail_from`, and what follows the last newline of a plain file (empty when it ends in one): a last line still
    being written, or a whole one written with no newline, which `compare` reads when it is a JSON object. Empty for
    a `.jsonl.gz` file, whose tail holds its last line already."""
    if is_gzip_records(path):
        return (*_gzip_tail_from(path), b"")
    try:
        size = path.stat().st_size
        with path.open("rb") as file:
            at = max(0, size - _TAIL_BYTES)
            file.seek(at)
            tail = file.read()
    except OSError:
        return [], False, 0, b""
    lines = tail.split(b"\n")
    if size > _TAIL_BYTES:
        cut = len(lines[0]) + 1  # the first piece starts mid-line
        lines = lines[1:]
        at = at + cut if len(lines) > 1 else size  # no whole line in the window: all of it is before
    # What follows the last newline is not finished as a line; it starts a line where a newline is before it.
    return lines[:-1], size <= _TAIL_BYTES, at, lines[-1] if lines else b""


# --- The attempts in the part of a file before its last megabyte (L21) ---------------------
#
# A rank's last line stands only when its attempt is the newest in the file, and an attempt seen
# only in the middle of a file larger than a megabyte was not seen (L21, lane Z5, Nov 20, 2026).
# The part before the last megabyte is read for the attempts its lines name, without parsing the
# lines: a record as the sink writes it starts with `schema_version`, `run_id`, `rank` and
# `attempt`, in that order (`json.dumps` of the record, with or without spaces), and those four
# are read from the line's start. Each line after it that starts with the same bytes is of the
# same rank, run and attempt, and one search in C passes over them all. A line that does not start
# so (another writer's order, no `attempt`, a value of another type) is parsed whole, as `compare`
# reads it, so the attempts found are the ones a full parse finds. The two differ only for a line
# that is not JSON whose start reads as a record (a killed process's half line with the next
# record written onto it): its attempt is counted here and not by a reader. That can only add an
# attempt, and so only make the file be read whole (slower, never wrong). A record that names
# `rank` or `attempt` twice is read by its first here and by its last by a reader; no writer of
# ours does that.
#
# Cost (measured here, the files in the page cache; from disk it is the disk's read rate): every
# byte of each file larger than a megabyte is read at each listing, about 1.5 GB a second on the
# recorded 6 to 17 MB captures (a full parse is about 120 MB a second) and 0.9 GB a second on a
# file of a million 114-byte lines of one rank. A file whose ranks change from one line to the
# next is stepped a line at a time: 8 or 2,000 ranks line by line, about 0.6 times a full parse's
# time; a new rank or attempt on nearly every line (100,000 ranks), about 1.3 times. Lines that
# start in another order are each parsed, at a full parse's rate. Within one process (the MCP server lists the
# runs at each call) a file that only grew is read from where the last scan stopped (`_SCANNED`).
# The file is read whole, parsed, only when an attempt newer than the last megabyte's is in the
# part before it.

_JSON_STRING = rb'"(?:[^"\\\r\n]|\\.)*"'
_SPACE = rb"[ \t\r]*"  # JSON's spaces within a line
# The start of a line as the sink writes a record, to the character after `attempt`'s value: its
# groups are the run ID, rank and attempt as JSON.
_RECORD_HEAD = re.compile(
    rb"\{" + _SPACE + rb'"schema_version"' + _SPACE + rb":" + _SPACE + rb"-?\d+" + _SPACE + rb"," + _SPACE
    + rb'"run_id"' + _SPACE + rb":" + _SPACE + rb"(" + _JSON_STRING + rb")" + _SPACE + rb"," + _SPACE
    + rb'"rank"' + _SPACE + rb":" + _SPACE + rb"(-?\d+)" + _SPACE + rb"," + _SPACE
    + rb'"attempt"' + _SPACE + rb":" + _SPACE + rb"(-?\d+|" + _JSON_STRING + rb")" + _SPACE + rb"[,}]"
)
_SCAN_BLOCK = 8 << 20  # read and matched at a time
_CHECK_BYTES = 256  # the bytes before where a scan stopped, kept to see the file is the one scanned
_SCANNED: dict[str, tuple[tuple[int, int], int, bytes, bytes, dict[int, dict[Any, None]]]] = {}
_SCANNED_MOST = 4096
_SKIPS_MOST = 1024


def _decode_head(groups: tuple[bytes, bytes, bytes], decoded: dict[Any, Any]) -> Any:
    """`(rank, (run, attempt))` from a line's three groups, or None when one is not JSON."""
    found = decoded.get(groups, decoded)
    if found is decoded:
        try:
            run, rank, attempt = (_json_loads(group) for group in groups)
            found = (rank, (run if isinstance(run, str) else "", attempt))
        except ValueError:
            found = None
        decoded[groups] = found
    return found


def _scan_block(block: bytes, found: dict[int, dict[Any, None]], decoded: dict[Any, Any],
                skips: dict[bytes, Any]) -> None:
    """Add the keys of the lines of `block` (whole lines, the last ending in a newline) to
    `found`. A line that starts as a record is read from its start, and every line after it that
    starts with the same bytes, to the character after the attempt, is of the same rank, run and
    attempt: they are passed over by one search for the next line that does not (in C). A line
    that does not start as a record is parsed whole."""
    from .evidence import _run_of

    at, size = 0, len(block)
    while at < size:
        head = _RECORD_HEAD.match(block, at)
        key = _decode_head(head.groups(), decoded) if head is not None else None
        if key is None:
            end = block.index(b"\n", at) + 1
            record = _record_of(block[at:end])
            rank = _record_rank(record)
            # A scalar-only record names no attempt of its own here: the training records' attempts
            # are the ones resolved (WAVE_AL_CONTRACT.md section 4.6).
            if record is not None and rank is not None and not is_scalar_record(record):
                key = (rank, (_run_of(record), record.get("attempt", 0)))
            at = end
        else:
            start = block[at:head.end()]
            at = block.index(b"\n", at) + 1
            # The search pays only where the next line starts the same way: a file whose ranks
            # change from line to line is stepped a line at a time, never a pattern a line.
            if block.startswith(start, at):
                skip = skips.get(start)
                if skip is None:
                    if len(skips) >= _SKIPS_MOST:
                        skips.clear()
                    skip = skips[start] = re.compile(rb"\n(?!" + re.escape(start) + rb")")
                after = skip.search(block, at)
                at = after.end() if after is not None else size
        if key is not None:
            try:
                found.setdefault(key[0], {}).setdefault(key[1], None)
            except TypeError:  # an attempt that is not a number or a string: no reader orders it
                continue


def _scan_lines(file: Any, start: int, before: int, found: dict[int, dict[Any, None]]) -> int:
    """Read the lines of `file` from byte `start` (a line's start) that start before `before`,
    and add each rank's `(run, attempt)` keys to `found` in the order they first appear. The byte
    after the last line read is returned. A last line with no newline is not read."""
    decoded: dict[Any, Any] = {}
    skips: dict[bytes, Any] = {}
    file.seek(start)
    at = start
    while at < before:
        block = file.read(min(_SCAN_BLOCK, before - at))
        if not block:
            break
        if not block.endswith(b"\n"):
            block += file.readline()  # the line that starts in the block, whole
            if not block.endswith(b"\n"):  # the file's last line, not finished
                block = block[: block.rfind(b"\n") + 1]
                if block:
                    _scan_block(block, found, decoded, skips)
                    at += len(block)
                break
        _scan_block(block, found, decoded, skips)
        at += len(block)
    return at


def _scan_gzip(file: Any, start: int, before: int, found: dict[int, dict[Any, None]]) -> int:
    """`_scan_lines` for a `.jsonl.gz` file: the members from `start` (a member's start) to `before`
    read a block of text at a time (`sink.read_members`, a cut member as one line no record is read
    from), and the byte after the last member read."""
    decoded: dict[Any, Any] = {}
    skips: dict[bytes, Any] = {}
    at = start
    while at < before:
        got = read_members(file, at, before, most_bytes=_SCAN_BLOCK, final=True)
        if got.end <= at:
            break
        if got.data:
            _scan_block(got.data, found, decoded, skips)
        at = got.end
    return at


def _scan_file(path: Path, before: int) -> tuple[dict[int, list[tuple[str, Any]]], bool]:
    """`_attempts_in_file`, and whether every line that starts before `before` was read: False
    when the file could not be read, or was cut or replaced while it was, so the ranks found are
    not all of the part's (lane AA5: the count of ranks is settled only by a whole scan). For a
    `.jsonl.gz` file the bytes are the file's own (compressed) and `before` is a member's start."""
    found: dict[int, dict[Any, None]] = {}
    end = -1
    try:
        stat = path.stat()
        name = os.path.abspath(path)
        ident = (stat.st_dev, stat.st_ino)
        with path.open("rb") as file:
            head = file.read(_CHECK_BYTES)
            start = 0
            held = _SCANNED.get(name)
            if held is not None and held[0] == ident and held[1] <= min(before, stat.st_size) and held[3] == head[:len(held[3])]:
                file.seek(max(0, held[1] - _CHECK_BYTES))
                if file.read(held[1] - max(0, held[1] - _CHECK_BYTES)) == held[2]:
                    start = held[1]
                    found = {rank: dict(keys) for rank, keys in held[4].items()}
            end = (_scan_gzip if is_gzip_records(path) else _scan_lines)(file, start, before, found)
            file.seek(max(0, end - _CHECK_BYTES))
            check = file.read(end - max(0, end - _CHECK_BYTES))
        _SCANNED.pop(name, None)
        if len(_SCANNED) >= _SCANNED_MOST:
            _SCANNED.pop(next(iter(_SCANNED)))
        _SCANNED[name] = (ident, end, check, head, {rank: dict(keys) for rank, keys in found.items()})
    except OSError:
        pass
    # `before` is where a line starts (`_tail_from`), so a scan that read every line before it
    # stops on it; one that stopped short (a read that failed, a file cut) did not.
    return {rank: list(keys) for rank, keys in found.items()}, end == before


def _tail_lines(path: Path) -> list[bytes]:
    """The whole lines of a `.jsonl` file's last megabyte, last line last."""
    return _tail(path)[0]


def _last_of(lines: list[bytes]) -> dict[str, Any] | None:
    """The last whole line that is a training record, as a record: a scalar-only record after it
    is passed over, since its step is a series point and never the run's (WAVE_AL_CONTRACT.md
    section 4.6, case `scalar_first_and_last_line`)."""
    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            found = _json_loads(line)
        except ValueError:
            continue
        if is_scalar_record(found):
            continue
        return found if isinstance(found, dict) else None
    return None


def _last_record(path: Path) -> dict[str, Any] | None:
    """The last whole line of a `.jsonl` file, read from its last megabyte only."""
    return _last_of(_tail_lines(path))


def _record_of(line: bytes) -> dict[str, Any] | None:
    if not line.strip():
        return None
    try:
        found = _json_loads(line)
    except ValueError:
        return None
    return found if isinstance(found, dict) else None


def _record_rank(record: Mapping[str, Any] | None) -> int | None:
    """A record's rank, as `compare` reads it (no `rank` is rank 0); None for no record."""
    if record is None:
        return None
    value = record.get("rank", 0)
    return value if isinstance(value, int) and not isinstance(value, bool) else None
