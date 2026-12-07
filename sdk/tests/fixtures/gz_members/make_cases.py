"""Writes cases.json: gzip records files as bytes (base64), each with what the member reading rule
gives for it (`sink.read_members`), read live (a reader that waits at a member not complete) and
whole (`final`). pytest (`tests/test_lane_gz_records.py`) and `cargo test`
(`server/tests/lane_gz_members_test.rs`) both read this file, so the SDK's reader and the server's folder
reader keep one rule, a header's CRC-16 included (checked by both since Dec 6, 2026). Run from `sdk/`: `python tests/fixtures/gz_members/make_cases.py`.

The bytes are made here once and kept: a member's deflate data depends on the zlib that made it, so
the file is the case, not this script's output on another machine. Expected values are this package's
reader's, checked by hand in the test for the cases that name what they hold."""

from __future__ import annotations

import base64
import gzip
import json
import struct
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))

from tensorquill import sink  # noqa: E402


def line(n: int, width: int = 0) -> bytes:
    pad = ',"pad":"' + "x" * width + '"' if width else ""
    return b'{"run_id":"r","rank":0,"attempt":1,"step":%d%s}\n' % (n, pad.encode())


def lines(a: int, b: int, width: int = 0) -> bytes:
    return b"".join(line(n, width) for n in range(a, b))


def foreign(text: bytes, name: bytes | None = None, header_crc: int | None = None) -> bytes:
    """A member as a gzip tool writes one: no TQ field, a file name when given, and with `header_crc` a header CRC-16
    (FHCRC, RFC 1952 section 2.3.1): the low 16 bits of the CRC-32 of the header before it, xor `header_crc` (0 for
    the right one)."""
    flags = (0x08 if name else 0) | (0x02 if header_crc is not None else 0)
    header = b"\x1f\x8b\x08" + bytes([flags]) + b"\x00\x00\x00\x00\x00\x03" + ((name + b"\x00") if name else b"")
    if header_crc is not None:
        header += struct.pack("<H", (zlib.crc32(header) & 0xFFFF) ^ header_crc)
    compressor = zlib.compressobj(6, zlib.DEFLATED, -15)
    body = compressor.compress(text) + compressor.flush()
    return header + body + struct.pack("<II", zlib.crc32(text), len(text))


def cases() -> list[dict]:
    m = sink.gzip_member
    a, b, c = m(lines(0, 10)), m(lines(10, 11)), m(lines(11, 30, width=40))
    out: list[dict] = []

    def add(name: str, data: bytes, most: int = sink.MEMBER_MOST_BYTES, note: str = "") -> None:
        out.append({"name": name, "note": note, "most": most, "bytes": base64.b64encode(data).decode()})

    add("empty", b"")
    add("three_members", a + b + c, note="every member complete")
    for cut in (1, 5, 10, 19, 20, 21, len(c) // 2, len(c) - 8, len(c) - 1):
        add(f"last_cut_at_{cut}", a + b + c[:cut], note="the last member cut short: waited on live, one cut line whole")
    for cut in (1, 3, 10, 20, len(b) - 1):
        add(f"cut_then_member_{cut}", a + b[:cut] + c, note="a new session's member after a cut one: one cut line")
    add("two_cuts", a[:7] + b[:9] + c, note="two cut members in a row, then one complete: one cut line for both")
    add("cut_then_cut_last", a + b[:9] + c[:30], note="a cut member, then another not complete at the end")
    add("garbage_first", b"not gzip at all\n" + a, note="bytes that are no member, then a member")
    add("garbage_only", b"not gzip at all\n", note="bytes that are no member: waited on live, one cut line whole")
    add("foreign_member", foreign(lines(30, 33), b"x.rank0.jsonl") + a, note="a gzip tool's member, then the sink's")
    add("foreign_cut_last", a + foreign(lines(30, 33))[:-3], note="a gzip tool's member cut at the end")
    add("no_newline_member", m(b'{"run_id":"r","rank":0,"attempt":1,"step":40}') + b,
        note="a member whose text has no last newline: read with one added")
    bad_crc = bytearray(a)
    bad_crc[-8] ^= 0xFF
    add("bad_crc_then_member", bytes(bad_crc) + b, note="a CRC that does not match: cut, the next member read")
    long_declared = bytearray(a)
    long_declared[16:20] = struct.pack("<I", len(a) + 4)
    add("declared_too_long", bytes(long_declared) + b"\x00\x00\x00\x00" + b,
        note="a TQ length past the member's end: not complete, the next member read")
    add("over_the_bound", a + m(lines(50, 60)) + b, most=400,
        note="with a bound of 400 bytes of text, the second member (over it) is cut")
    add("python_gzip_module", gzip.compress(lines(60, 63), mtime=0) + gzip.compress(lines(63, 64), mtime=0),
        note="members of Python's gzip module, no TQ field")
    add("header_crc_member", foreign(lines(70, 73), b"x.rank0.jsonl", header_crc=0) + a,
        note="a gzip tool's member with a header CRC-16 that matches, then the sink's: both read")
    add("bad_header_crc_then_member", foreign(lines(70, 73), b"x.rank0.jsonl", header_crc=0x5A5A) + a,
        note="a header CRC-16 that does not match: cut, the next member read")
    add("bad_header_crc_last", a + foreign(lines(70, 73), header_crc=0x0001),
        note="a header CRC-16 that does not match, last: not complete")
    return out


def expected(case: dict) -> dict:
    import io

    data = base64.b64decode(case["bytes"])
    found = {}
    for mode, final in (("live", False), ("whole", True)):
        read = sink.read_members(io.BytesIO(data), 0, len(data), final=final, most=case["most"])
        found[mode] = {"text": base64.b64encode(read.data).decode(), "end": read.end, "cut": read.cut,
                       "members": read.members, "waiting": read.waiting}
    return found


def main() -> None:
    made = cases()
    for case in made:
        case.update(expected(case))
    document = {"about": __doc__.splitlines()[0], "cut_line": sink.CUT_LINE.decode(), "cases": made}
    (HERE / "cases.json").write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    print(f"{len(made)} cases")


if __name__ == "__main__":
    main()
