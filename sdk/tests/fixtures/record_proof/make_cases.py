"""Writes cases.json: records files as bytes (base64), plain and gzip, each with the place and the hash
of every line as the upload proof defines them. pytest (the sender's tests) and `cargo test` (the
server's proof and folder route) both read this file, so the SDK and the server keep one rule. Run from
`sdk/`: `python tests/fixtures/record_proof/make_cases.py`.

The rule, as decided on Dec 4, 2026 (nothing was built against it when this file was first written):

- A record's hash is SHA-256 over its line's bytes without the final newline; for a gzip records file,
  over the line of the member's text.
- A record's place is `[start, end)` with `line` and `lines`. In a plain file: the line's byte range,
  newline included, line 0 of 1. In a gzip file: the member's range in the file's (compressed) bytes,
  the line's index in the member's text and the number of lines in that member.
- `source_id` is the hex SHA-256 of the file's first unit: the first line with its newline, or the
  first member's bytes.
- A line that is not sent (blank, not JSON, not an object of this run) is listed as skipped by its
  place, so the places of the rows of a batch and its skipped lines tile the batch's byte range.

The gzip bytes are made here once and kept: a member's deflate data depends on the zlib that made it,
so the file is the case, not this script's output on another machine. The expected values are worked
out here from the members as they were put together, not by the package's sender."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))

from tensorquill import sink  # noqa: E402

RUN = "r"


def step(n: int, value: float = 0.5) -> bytes:
    return b'{"run_id":"r","rank":0,"attempt":1,"step":%d,"loss":%r}\n' % (n, value)


def kind_of(line: bytes) -> str:
    """Whether the sender sends this line: a JSON object of the run, or skipped."""
    if not line.strip():
        return "skipped"
    try:
        record = json.loads(line)
    except ValueError:
        return "skipped"
    return "record" if isinstance(record, dict) and record.get("run_id") == RUN else "skipped"


def split(text: bytes) -> list[bytes]:
    return text.splitlines(keepends=True)


def place(start: int, end: int, index: int, count: int, line: bytes) -> dict:
    return {"start": start, "end": end, "line": index, "lines": count, "kind": kind_of(line),
            "sha256": hashlib.sha256(line[:-1] if line.endswith(b"\n") else line).hexdigest()}


def plain(name: str, text: bytes, note: str) -> dict:
    places, at = [], 0
    for line in split(text):
        places.append(place(at, at + len(line), 0, 1, line))
        at += len(line)
    first = split(text)[0] if text else b""
    return {"name": name, "note": note, "gzip": False, "bytes": base64.b64encode(text).decode(),
            "source_id": hashlib.sha256(first).hexdigest(), "places": places}


def members(name: str, texts: list[bytes], note: str) -> dict:
    places, data, at = [], b"", 0
    made = [sink.gzip_member(text) for text in texts]
    for text, member in zip(texts, made):
        lines = split(text)
        for index, line in enumerate(lines):
            places.append(place(at, at + len(member), index, len(lines), line))
        at += len(member)
        data += member
    return {"name": name, "note": note, "gzip": True, "bytes": base64.b64encode(data).decode(),
            "source_id": hashlib.sha256(made[0]).hexdigest(), "places": places}


def cases() -> list[dict]:
    return [
        plain("plain_five", b"".join(step(n) for n in range(5)), "five records, nothing skipped"),
        plain("plain_blank_and_torn",
              step(0) + b"\n" + step(1) + b'{"run_id":"r","rank":0,"att\n' + step(2),
              "a blank line and a line that is not JSON between records: both skipped, the places still tile"),
        plain("plain_other_run",
              step(0) + b'{"run_id":"other","rank":0,"attempt":1,"step":1}\n' + step(2),
              "a line of another run: skipped"),
        plain("plain_changed_value", b"".join(step(n, 0.25 if n == 2 else 0.5) for n in range(5)),
              "plain_five with another value at step 2: the same places, another hash for that line only"),
        members("gzip_three_members",
                [b"".join(step(n) for n in range(3)), step(3), b"".join(step(n) for n in range(4, 6))],
                "members of three, one and two lines: every line of a member has the member's range"),
        members("gzip_skipped_line", [step(0) + b"\n" + step(1), step(2)],
                "a blank line inside a member: skipped by its line index in the member"),
    ]


def main() -> None:
    made = cases()
    document = {"about": __doc__.splitlines()[0], "run_id": RUN, "cases": made}
    (HERE / "cases.json").write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    print(f"{len(made)} cases")


if __name__ == "__main__":
    main()
