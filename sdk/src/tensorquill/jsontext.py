"""JSON text read from outside this process (a stored row's column, a `.jsonl` line, a report, a status, a
manifest, a client's message), parsed so that nesting can never stop a reader.

Python's `json.loads` recurses once a level: text nested deeper than the interpreter allows raises
`RecursionError`, which no reader's `except ValueError` catches (about 1,000 levels on Python 3.10 and 3.11,
measured near 20,000 on 3.12, Nov 30, 2026), and a value that parses can still break a later recursive step
(`copy.deepcopy`, `json.dumps`). No record, report or status this package writes nests more than a dozen
levels, so `loads` refuses anything deeper than `DEPTH_LIMIT` with `DeepJSONError`, a `ValueError`: each
reader then treats it as it treats text that does not parse (a stored column not read, a line left out, a file
that cannot be read). The depth is measured on the text before it is parsed, by removing the strings and then
the innermost pairs of brackets, one pass a level, so a deep text costs at most `DEPTH_LIMIT` passes and is never
parsed. Imports the standard library only.
"""

from __future__ import annotations

import json
import re
from typing import Any

DEPTH_LIMIT = 100
_STRING = re.compile(r'"(?:[^"\\]|\\.)*"', re.S)
_NOT_BRACKET = re.compile(r"[^\[\]{}]+")
_PAIR = re.compile(r"\{\}|\[\]")


class DeepJSONError(ValueError):
    """JSON text nested deeper than `DEPTH_LIMIT` levels: refused as not readable, before it is parsed."""


def depth_over(text: str, limit: int = DEPTH_LIMIT) -> bool:
    """Whether `text`'s brackets, outside its strings, nest more than `limit` levels deep."""
    brackets = _NOT_BRACKET.sub("", _STRING.sub("", text))
    depth = 0
    while brackets:
        fewer = _PAIR.sub("", brackets)
        if fewer == brackets:  # unbalanced: not JSON, which json.loads then says
            return False
        brackets, depth = fewer, depth + 1
        if depth > limit:
            return True
    return False


def loads(text: str | bytes | bytearray) -> Any:
    """`json.loads(text)`, but text nested deeper than `DEPTH_LIMIT` raises `DeepJSONError` (a `ValueError`)
    instead of being parsed, and a `RecursionError` while parsing is one too."""
    if isinstance(text, (bytes, bytearray)):
        opened = text.count(b"{") + text.count(b"[")
    else:
        opened = text.count("{") + text.count("[")
    if opened > DEPTH_LIMIT:
        shown = text.decode("utf-8", "replace") if isinstance(text, (bytes, bytearray)) else text
        if depth_over(shown):
            raise DeepJSONError(f"JSON nested more than {DEPTH_LIMIT} levels deep")
    try:
        return json.loads(text)
    except RecursionError:
        raise DeepJSONError(f"JSON nested too deep to parse here (more than {DEPTH_LIMIT} levels)") from None
