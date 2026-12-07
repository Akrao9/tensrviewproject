"""The answer to one tool call (`call_tool`) and to one request line (`handle_line`, for tests): the arguments held to
the tool's schema, the answer made strict JSON and cut to fit a reply line of `MAX_ANSWER_BYTES` (`fit`), and the
JSON-RPC error codes. It needs no MCP package; the server on the MCP SDK (`mcp_server`) calls `call_tool`.

Divided out of `mcp_server.py` on Dec 6, 2026, moved without a change: `tensorquill.mcp_server` still gives every name
defined here.

Imports: the standard library and, of the package, `jsontext`, `mcp_source`, `mcp_series` and `mcp_tools`. It must
not import `mcp_server`, which imports it.
"""

from __future__ import annotations

import copy
import json
import math
import sys
import traceback
from typing import Any, Callable, Mapping

from .jsontext import loads as _json_loads
from .mcp_source import ToolError, Source
from .mcp_series import get_series
from .mcp_tools import TOOLS, _HANDLERS


MAX_ANSWER_BYTES = 50_000  # one whole reply line, so a long run cannot flood an agent's context


PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS = -32700, -32600, -32601, -32602


# --- Replies ------------------------------------------------------------------------------


def _strict(value: Any) -> Any:
    """`value` as strict JSON: a NaN or Inf becomes the string the capture writes for it."""
    if isinstance(value, float):
        return value if math.isfinite(value) else "nan" if math.isnan(value) else "inf" if value > 0 else "-inf"
    if isinstance(value, Mapping):
        return {str(key): _strict(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict(item) for item in value]
    return value if value is None or isinstance(value, (str, int, bool)) else str(value)


def _line(message: Any) -> bytes:
    """One reply as a line of ASCII: `json.dumps` escapes every other character."""
    return json.dumps(message, separators=(",", ":"), allow_nan=False).encode("ascii")


def _tool_reply(request_id: Any, text: str, is_error: bool) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": {"content": [{"type": "text", "text": text}], "isError": is_error}}


def _text(payload: Any) -> str:
    return json.dumps(payload, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


# What `fit` keeps at least of a part it cuts: a map's entries, a string's characters, a list's items. The second
# pass, made only when the first finds nothing to cut, cuts smaller maps and strings down to the smaller floors.
_KEEP = {"entries": 8, "characters": 128, "items": 4}
_KEEP_LOOSE = {"entries": 1, "characters": 64, "items": 4}


def _largest(value: Any, path: str, found: list[tuple[int, str, Any, Any]], parent: Any = None, key: Any = None,
             loose: bool = False) -> int:
    """The length of `value` as JSON, noting in `found` every part that can be cut: a list of
    more than four items, a string of more than 256 characters, and a map of more than sixteen
    entries unless one entry is most of it (then that entry is what to cut). `loose`: also a
    string longer than its loose floor and a map of two entries or more, so that an answer made
    of many small maps and short strings can still be cut."""
    if isinstance(value, dict):
        sizes = [
            len(json.dumps(k)) + 2 + _largest(v, f"{path}.{k}" if path else str(k), found, value, k, loose)
            for k, v in value.items()
        ]
        size = 2 + sum(sizes)
        if parent is not None and len(value) > (1 if loose else 16) and max(sizes) <= size / 2:
            found.append((size, path, parent, key))
        return size
    if isinstance(value, list):
        size = 2 + sum(1 + _largest(v, f"{path}[{i}]", found, value, i, loose) for i, v in enumerate(value))
        if len(value) > 4:
            found.append((size, path, parent, key))
        return size
    size = len(json.dumps(value))
    # Over the floor and the two characters of " …" the cut adds, so that each cut makes it shorter.
    if isinstance(value, str) and len(value) > (_KEEP_LOOSE["characters"] + 2 if loose else 256):
        found.append((size, path, parent, key))
    return size


def fit(payload: dict[str, Any], fits: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    """`payload`, cut until `fits` accepts it: the largest list, map or string loses its last
    quarter, again and again, and `truncated` says what is shown of each. The original is not
    changed. When no list, long string or large map is left, smaller maps and shorter strings
    are cut too (`_largest`'s `loose`). A `ToolError` when nothing is left to cut."""
    if fits(payload):
        return payload
    payload = copy.deepcopy(payload)
    cut: dict[str, tuple[int, int, str]] = {}
    for _ in range(400):
        notes = [f"{path}: {shown} of {total} {unit} shown" for path, (shown, total, unit) in cut.items()]
        trial = {**payload, "truncated": notes}
        if fits(trial):
            return trial
        found: list[tuple[int, str, Any, Any]] = []
        _largest(payload, "", found)
        floors = _KEEP
        if not found:
            _largest(payload, "", found, loose=True)
            floors = _KEEP_LOOSE
        if not found:
            break
        _, path, parent, key = max(found, key=lambda item: item[0])
        value = parent[key]
        if isinstance(value, str):
            keep, unit = max(len(value) * 3 // 4, floors["characters"]), "characters"
            parent[key] = value[:keep] + " …"
        elif isinstance(value, dict):
            keep, unit = max(len(value) * 3 // 4, floors["entries"]), "entries"
            parent[key] = dict(list(value.items())[:keep])
        else:
            keep, unit = max(len(value) * 3 // 4, floors["items"]), "items"
            parent[key] = value[:keep]
        cut[path] = (keep, cut[path][1] if path in cut else len(value), unit)
    raise ToolError(
        f"the answer is longer than {MAX_ANSWER_BYTES} bytes and could not be shortened further"
        + (f" (already cut: {'; '.join(notes)[:1000]})" if notes else "") + "."
    )


def call_tool(source: Source, request_id: Any, params: Mapping[str, Any], margin: int = 0) -> dict[str, Any]:
    """Answer `tools/call`. A tool that cannot answer replies with `isError` and the reason; an
    unknown tool is a protocol error, as the specification has it. The answer is cut to fit a reply line of
    `MAX_ANSWER_BYTES` less `margin`, the bytes the transport adds to this envelope (the SDK's on the
    2026-07-28 revision)."""
    name = params.get("name")
    if not isinstance(name, str) or name not in _HANDLERS:
        return _error(request_id, INVALID_PARAMS, f"Unknown tool: {name!r}. The tools are: {', '.join(_HANDLERS)}.")
    arguments = params.get("arguments")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return _error(request_id, INVALID_PARAMS, "`arguments` must be an object.")

    def fits(payload: dict[str, Any]) -> bool:
        return len(_line(_tool_reply(request_id, _text(_strict(payload)), False))) + 1 + margin <= MAX_ANSWER_BYTES

    try:
        allowed = next(tool for tool in TOOLS if tool["name"] == name)["inputSchema"]["properties"]
        unknown = [key for key in arguments if key not in allowed]
        if unknown:
            raise ToolError(f"{name} takes no argument named {', '.join(map(repr, unknown))}. It takes: {', '.join(allowed) or 'none'}.")
        handler = _HANDLERS[name]
        answer = handler(source, arguments, fits) if handler is get_series else handler(source, arguments)
        return _tool_reply(request_id, _text(fit(_strict(answer), fits)), False)
    except ToolError as error:
        return _tool_reply(request_id, str(error)[:4000], True)
    except (Exception, SystemExit) as error:  # a request must never take the server down
        traceback.print_exc(file=sys.stderr)
        text = f"{name} failed inside the server ({type(error).__name__}: {str(error)[:1000]}). The server is still running."
        return _tool_reply(request_id, text, True)


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def handle_line(source: Source, line: bytes) -> bytes:
    """For tests: the reply line to one request line, as the server answers `tools/list` and `tools/call`,
    through the same `TOOLS` and `call_tool`, with nothing of the protocol around them (no `initialize`, no
    `ping`, no batch, no notification: those are the MCP SDK's since Dec 4, 2026). Any other method is
    answered "Method not found". It needs no MCP package, so the tests of the answers run without one."""
    try:
        message = _json_loads(line.decode("utf-8"))
    except ValueError as error:
        return _line(_error(None, PARSE_ERROR, f"Parse error: the line is not JSON ({error})."))
    if not isinstance(message, dict):
        return _line(_error(None, INVALID_REQUEST, "A message must be a JSON object."))
    request_id, method = message.get("id"), message.get("method")
    params = message.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return _line(_error(request_id, INVALID_PARAMS, "`params` must be an object."))
    if method == "tools/list":
        return _line({"jsonrpc": "2.0", "id": request_id, "result": {"tools": list(TOOLS)}})
    if method == "tools/call":
        return _line(call_tool(source, request_id, params))
    return _line(_error(request_id, METHOD_NOT_FOUND, f"Method not found: {method}. handle_line has tools/list and tools/call."))
