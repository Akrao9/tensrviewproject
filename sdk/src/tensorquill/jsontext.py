"""JSON text read from outside this process (a stored row's column, a `.jsonl` line, a report, a status, a
manifest, a client's message), parsed so that nesting can never stop a reader.

Python's `json.loads` recurses once a level: text nested deeper than the interpreter allows raises
`RecursionError`, which no reader's `except ValueError` catches (about 1,000 levels on Python 3.10 and 3.11,
measured near 20,000 on 3.12, Nov 30, 2026), and a value that parses can still break a later recursive step
(`copy.deepcopy`, `json.dumps`). No record, report or status this package writes nests more than a dozen
levels, so `loads` refuses anything deeper than `DEPTH_LIMIT` with `DeepJSONError`, a `ValueError`: each
reader then treats it as it treats text that does not parse (a stored column not read, a line left out, a file
that cannot be read). The depth is measured on the text before it is parsed, and a deep text is never parsed: the
strings are removed, then everything but the brackets, and the brackets' running depth is counted (`depth_over`).
Each step is one pass of a built-in over the text's bytes, so the cost is linear in the text whatever it holds:
before Nov 30, 2026 a regular expression read each string, and text whose last string is never closed
(`"\"\"\"...`) was read again from each escaped quote (an hour for 1 MiB of it). Measured on an Apple M1 Pro,
Python 3.12, Nov 30, 2026, against `json.loads` alone: a document of evidence reports took 9, 152 and 631 ms
to read at 1, 16 and 64 MiB where `json.loads` took 5, 87 and 372; one long string value among 200 small lists
took 2, 33 and 131 ms where it took 1, 12 and 50 (the scan runs only on text with more than `DEPTH_LIMIT` brackets
that open). Imports the standard library only.
"""

from __future__ import annotations

import itertools
import json
import operator
from typing import Any

DEPTH_LIMIT = 100
# Of a JSON text's bytes (UTF-8 never puts an ASCII byte inside a longer character), only its quotes and brackets
# are kept once its escapes are gone; each bracket then counts as 2 when it opens and 0 when it closes, so that the
# running sum less the count read is the depth after it.
_KEEP = b'"[]{}'
_DROP = bytes(sorted(set(range(256)) - set(_KEEP)))
_STEP = bytes.maketrans(b"[{]}", b"\x02\x02\x00\x00")


class DeepJSONError(ValueError):
    """JSON text nested deeper than `DEPTH_LIMIT` levels: refused as not readable, before it is parsed."""


def depth_over(text: str | bytes | bytearray, limit: int = DEPTH_LIMIT, sizes: list[int] | None = None) -> bool:
    """Whether `text`'s brackets, outside its strings, nest more than `limit` levels deep: more brackets opened
    than closed at some point (text that never closes them is not JSON either). Each step is one pass of a
    built-in over the bytes (`bytes.replace`, `translate`, `split`, `itertools.accumulate`), with no regular
    expression, no loop in Python and nothing that goes back: an escaped backslash, then an escaped quote, is
    removed, so that every quote left opens or closes a string; everything but quotes and brackets is dropped; two
    quotes side by side are dropped (an empty string, or one string's end and the next one's start: either way no
    bracket is between them and every later quote keeps its place in the count), so that the quotes left are at
    most one more than the brackets; the brackets between every other quote are inside strings and dropped too (an
    unclosed last string runs to the end); and the running depth of what is left is counted. Only the last two
    steps make an object an element, and each is given no more elements than the text has brackets (and one more
    piece): `sizes`, when given, gets those two counts, the pieces between quotes and the brackets outside strings
    (`tests/test_deep_json.py` holds them). Before Nov 30, 2026 the pieces were one a quote, so a text of quotes
    alone made a list as long as itself, which took 8 to 10 times as long for four times the text on Linux."""
    if isinstance(text, (bytes, bytearray)):
        data = bytes(text)
        found = json.detect_encoding(data)  # as json.loads reads bytes: UTF-8, or UTF-16 or 32 by their zero bytes
        if not found.startswith("utf-8"):
            data = data.decode(found, "replace").encode("utf-8", "surrogatepass")
    else:
        data = text.encode("utf-8", "surrogatepass")
    if b"\\" in data:
        data = data.replace(b"\\\\", b"").replace(b'\\"', b"")
    data = data.translate(None, _DROP).replace(b'""', b"")
    pieces = data.split(b'"')
    steps = b"".join(pieces[0::2]).translate(_STEP)
    if sizes is not None:
        sizes[:] = [len(pieces), len(steps)]
    return max(map(operator.sub, itertools.accumulate(steps), itertools.count(1)), default=0) > limit


def loads(text: str | bytes | bytearray) -> Any:
    """`json.loads(text)`, but text nested deeper than `DEPTH_LIMIT` raises `DeepJSONError` (a `ValueError`)
    instead of being parsed, and a `RecursionError` while parsing is one too."""
    if isinstance(text, (bytes, bytearray)):
        opened = text.count(b"{") + text.count(b"[")
    else:
        opened = text.count("{") + text.count("[")
    if opened > DEPTH_LIMIT:
        if depth_over(text):
            raise DeepJSONError(f"JSON nested more than {DEPTH_LIMIT} levels deep")
    try:
        return json.loads(text)
    except RecursionError:
        raise DeepJSONError(f"JSON nested too deep to parse here (more than {DEPTH_LIMIT} levels)") from None
