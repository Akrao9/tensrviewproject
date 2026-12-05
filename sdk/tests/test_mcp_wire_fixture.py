"""The MCP server's tool list and answers as they were on the hand-written JSON-RPC server, held as a fixture.

`fixtures/mcp_wire/wire.json` was written from the hand-written server on Dec 4, 2026, before the server moved
onto the MCP Python SDK (lane M of the wave-1 build), by `fixtures/mcp_wire/make_wire.py`: the reply to
`initialize`, the tool list (names, titles, descriptions, input schemas, annotations), one answer of each of
the six tools on two small captures, and the answers to an unknown tool, an unknown argument and an argument of
the wrong type. These tests hold the server to it:

- in process, `TOOLS`, `INSTRUCTIONS` and `call_tool` give exactly what the fixture holds (this needs no
  MCP package, so the plain jobs run it);
- over a pipe, `python -m tensorquill.mcp_server` gives the same replies, read as JSON: the order of keys and
  how characters are escaped in a line are the transport's, and are not held.

The fixture was written on macOS with Python 3.12, and the plain jobs run on Linux with Python 3.10 to 3.14, so
against the fixture a tool's answer text is read as JSON and held as the golden files are (`test_golden.py`):
keys, order, text and integers exactly, a finite number to a relative 1e-12. Where the wire is compared with
`call_tool` in the same run, the text is held character for character. Before either, the folder's path, the
package version and `written_at_ms` are written as placeholders.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tensorquill import __version__, mcp_server

from test_mcp_server import child_env

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mcp_wire"
RECORDS = FIXTURE / "records"
CAPTURE = RECORDS / "wire.rank0.jsonl"


def _make_wire():
    spec = importlib.util.spec_from_file_location("make_wire", FIXTURE / "make_wire.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MAKE_WIRE = _make_wire()
WIRE = json.loads((FIXTURE / "wire.json").read_text(encoding="utf-8"))


def _normalized(reply: dict) -> dict:
    return MAKE_WIRE.normalize(reply, RECORDS, __version__)


def _read(value):
    """A reply with each text block read as JSON where it is JSON (an error's words are not)."""
    if isinstance(value, dict):
        return {key: _read(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_read(item) for item in value]
    if isinstance(value, str) and value[:1] in "{[":
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def changes(held, now, path: str = "") -> list[str]:
    """Where `now` differs from `held`, by `test_golden.py`'s rule: kinds of value, keys, lengths, order,
    integers and text exactly, a finite number to a relative 1e-12."""
    if type(held) is not type(now):
        return [f"{path}: {held!r} != {now!r}"]
    if isinstance(held, dict):
        out = [f"{path}: keys differ by {sorted(set(held) ^ set(now))}"] if set(held) != set(now) else []
        return out + [d for key in held if key in now for d in changes(held[key], now[key], f"{path}.{key}")]
    if isinstance(held, list):
        if len(held) != len(now):
            return [f"{path}: {len(held)} items != {len(now)}"]
        return [d for i, (a, b) in enumerate(zip(held, now)) for d in changes(a, b, f"{path}[{i}]")]
    same = math.isclose(held, now, rel_tol=1e-12, abs_tol=0.0) if isinstance(held, float) else held == now
    return [] if same else [f"{path}: {held!r} != {now!r}"]


def differences(fixture_reply: dict, reply: dict) -> list[str]:
    """`reply`, normalized, against the fixture's, by the rule above."""
    return changes(_read(fixture_reply), _read(_normalized(reply)))


def test_the_fixture_asks_what_the_generator_asks_and_names_no_local_path():
    assert WIRE["requests"] == MAKE_WIRE.requests()
    text = (FIXTURE / "wire.json").read_text(encoding="utf-8")
    assert str(FIXTURE) not in text and str(Path.home()) not in text
    assert [reply["id"] for reply in WIRE["replies"]] == [request["id"] for request in WIRE["requests"]]


def test_the_tool_list_and_the_instructions_are_the_fixtures():
    [hello, listed] = WIRE["replies"][:2]
    assert listed["result"]["tools"] == list(mcp_server.TOOLS)
    assert [tool["name"] for tool in mcp_server.TOOLS] == list(mcp_server._HANDLERS)
    assert hello["result"]["instructions"] == mcp_server.INSTRUCTIONS
    assert hello["result"]["serverInfo"] == {"name": "tensorquill", "title": "TensorQuill evidence (read-only)", "version": "<VERSION>"}


def test_call_tool_answers_each_call_of_the_fixture_as_written():
    """In process: the same function the server calls for `tools/call`, with the same request id."""
    source = mcp_server.Source(CAPTURE)
    calls = [(request, reply) for request, reply in zip(WIRE["requests"], WIRE["replies"]) if request["method"] == "tools/call"]
    assert len(calls) == 11
    for request, reply in calls:
        assert not differences(reply, mcp_server.call_tool(source, request["id"], request["params"])), request


def test_the_server_answers_the_fixture_over_its_standard_input_and_output(tmp_path):
    """Each request sent once the one before it is answered, `notifications/initialized` after `initialize`;
    every reply read back as JSON and compared whole with the fixture's, and a tool's text character for character
    with `call_tool`'s for the same request. Needs the `mcp` package since the server runs on the MCP SDK
    (Dec 4, 2026); it passed on the hand-written server before, compared then with the fixture exactly."""
    pytest.importorskip("mcp")
    source = mcp_server.Source(CAPTURE)
    log = (tmp_path / "server.log").open("wb")
    process = subprocess.Popen([sys.executable, "-m", "tensorquill.mcp_server", str(CAPTURE)], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=log, cwd=tmp_path, env=child_env())
    try:
        for request, expected in zip(WIRE["requests"], WIRE["replies"]):
            process.stdin.write(json.dumps(request).encode() + b"\n")
            process.stdin.flush()
            line = process.stdout.readline()
            assert line.endswith(b"\n"), (request, line, (tmp_path / "server.log").read_bytes()[-2000:])
            reply = json.loads(line)
            assert not differences(expected, reply), request
            if request["method"] == "tools/call":
                assert _normalized(reply) == _normalized(mcp_server.call_tool(source, request["id"], request["params"])), request
            if request["method"] == "initialize":
                process.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
                process.stdin.flush()
        process.stdin.close()
        assert process.wait(30) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(30)
        for stream in (process.stdin, process.stdout, log):
            if not stream.closed:
                stream.close()
    assert list(tmp_path.iterdir()) == [tmp_path / "server.log"]  # the server wrote nothing beside its log
    assert sorted(os.listdir(RECORDS)) == ["twin.rank0.jsonl", "wire.rank0.jsonl"]
