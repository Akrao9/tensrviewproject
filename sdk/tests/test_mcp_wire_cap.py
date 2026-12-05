"""Reply lines within `MAX_ANSWER_BYTES` on the MCP server's real wire, since the MCP SDK writes them (Dec 4, 2026).

The hand-written server measured and cut every reply line itself (`_reply_line`, BUG-25, wave AO). Since the
server moved onto the SDK's low-level `Server` (lane M of the wave-1 build), the SDK writes the lines, as UTF-8,
with the envelope of the revision in use. What is still ours, and held here through a real server process:

- a tool's answer is cut by `fit` to a line measured as the hand-written server wrote it, escaping every
  character outside ASCII (six or twelve bytes each), which is never shorter than the SDK's line on a handshake
  revision; on the 2026-07-28 revision the SDK adds `resultType` and its `_meta` server stamp, and nothing else;
- a tool's error is cut by `call_tool` to 4,000 characters, and a failure inside a tool to 1,000, so either fits
  with a long id;
- an unknown tool's message, which repeats the name asked for, is cut to 4,000 characters as well.

What the SDK now owns, and these tests do not hold: a reply whose id alone is too long for the cap, an unknown
method's name (the SDK echoes it in `data`), ids that are not strings or finite numbers, and batches.

They need the `mcp` package and are skipped without it.
"""
from __future__ import annotations

import json
import math

import pytest

from tensorquill import mcp_server

from test_mcp_server import Client, write_capture

ROCKET = "\U0001F680"  # four bytes as UTF-8, twelve as the hand-written server escaped it
MODERN = {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientInfo": {"name": "test", "version": "0"},
          "io.modelcontextprotocol/clientCapabilities": {}}


@pytest.fixture
def server(tmp_path):
    """A server on a capture of 10,000 steps, the client's lines and the server's sent and read by hand."""
    records = [{"schema_version": 1, "run_id": "long", "rank": 0, "attempt": 1, "step": step, "ts": 1.7e9 + step,
                "grad_norms": {f"p{i}": 0.1 + 0.001 * math.sin(step + i) for i in range(3)},
                "scalars": {"loss": 2.0 + math.sin(step / 7) / 3}} for step in range(10_000)]
    capture = write_capture(tmp_path / "long.jsonl", records)
    (tmp_path / "cwd").mkdir()
    client = Client(capture, cwd=tmp_path / "cwd", log=tmp_path / "server.log")
    client.capture = capture
    yield client
    client.kill()


def _ask(client: Client, request_id, method: str, params: dict) -> tuple[dict, bytes]:
    """One request and its reply, which `Client.read` holds to strict JSON within the cap; with the line as sent."""
    client.send_line(json.dumps({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}).encode())
    reply = client.read()
    assert reply["id"] == request_id
    return reply, json.dumps(reply, separators=(",", ":"), ensure_ascii=False).encode()


def test_a_tools_error_naming_a_long_name_outside_ascii_fits_with_a_long_id(server):
    server.initialize()
    reply, _ = _ask(server, "x" * 5000, "tools/call", {"name": "get_series", "arguments": {"kind": "scalar", "name": ROCKET * 4500}})
    assert reply["result"]["isError"] is True and len(reply["result"]["content"][0]["text"]) == 4000


def test_an_unknown_tool_with_a_long_name_is_a_protocol_error_that_fits(server):
    server.initialize()
    reply, _ = _ask(server, 1, "tools/call", {"name": "x" * 60_000, "arguments": {}})
    assert reply["error"]["code"] == mcp_server.INVALID_PARAMS and len(reply["error"]["message"]) == 4000
    assert reply["error"]["message"].startswith("Unknown tool: 'xxx")


def test_a_failure_inside_a_tool_fits_with_a_long_id_as_the_sdk_writes_it(monkeypatch):
    """In process (a tool cannot be made to fail inside a child): `call_tool` cuts the failure's words to 1,000
    characters, so with an id of 40,000 bytes the reply fits as the SDK writes it, in UTF-8."""
    def failing(source, arguments):
        raise RuntimeError(ROCKET * 3000)
    monkeypatch.setitem(mcp_server._HANDLERS, "list_incidents", failing)
    reply = mcp_server.call_tool(mcp_server.Source("absent"), "x" * 40_000, {"name": "list_incidents", "arguments": {}})
    assert reply["result"]["isError"] is True and "failed inside the server (RuntimeError" in reply["result"]["content"][0]["text"]
    line = json.dumps(reply, separators=(",", ":"), ensure_ascii=False).encode()
    assert len(line) + 1 <= mcp_server.MAX_ANSWER_BYTES


def test_an_answer_is_measured_on_a_line_never_shorter_than_the_sdks_and_the_2026_revision_adds_only_its_envelope(server):
    """The same calls on a handshake connection and on a 2026-07-28 one: the handshake reply is the hand-written
    envelope with no byte more than `fit` measured, and the 2026 reply is that with `resultType` and the SDK's
    `_meta` server stamp added. Measured on an Apple M1 Pro on Dec 4, 2026: the 2026 envelope is 155 bytes longer
    with this server's name, title and version, so an answer `fit` cut to the cap can be that much over it there."""
    calls = [("get_series", {"name": "loss", "max_points": 1000}), ("get_series", {"name": "p1"}), ("list_incidents", {})]
    source = mcp_server.Source(server.capture)
    ours = [mcp_server._line(mcp_server.call_tool(source, n, {"name": name, "arguments": arguments}))
            for n, (name, arguments) in enumerate(calls, 1)]
    server.initialize()
    legacy = [_ask(server, n, "tools/call", {"name": name, "arguments": arguments}) for n, (name, arguments) in enumerate(calls, 1)]
    server.close()
    (server.capture.parent / "cwd2").mkdir()
    modern_client = Client(server.capture, cwd=server.capture.parent / "cwd2", log=server.capture.parent / "server2.log")
    try:
        modern = [_ask(modern_client, n, "tools/call", {"name": name, "arguments": arguments, "_meta": MODERN})
                  for n, (name, arguments) in enumerate(calls, 1)]
        assert modern_client.close() == 0
    finally:
        modern_client.kill()
    for mine, (old, old_line), (new, new_line) in zip(ours, legacy, modern):
        assert json.loads(mine) == old and len(old_line) <= len(mine)
        stamp = new["result"].pop("_meta")
        assert new["result"].pop("resultType") == "complete" and new == old
        assert stamp == {"io.modelcontextprotocol/serverInfo": {"name": "tensorquill", "title": "TensorQuill evidence (read-only)",
                                                               "version": mcp_server.__version__}}
        assert len(new_line) - len(old_line) == len(',"resultType":"complete","_meta":') + len(json.dumps(stamp, separators=(",", ":")))


def _named(folder, name: str):
    """A capture of ten steps whose one logged scalar is called `name`."""
    folder.mkdir(parents=True, exist_ok=True)
    return write_capture(folder / "n.jsonl", [{"schema_version": 1, "run_id": "n", "rank": 0, "attempt": 1, "step": step,
                                              "ts": 1.7e9 + step, "scalars": {name: 1.0 + step / 8}} for step in range(10)])


def _measured(folder, length: int) -> int:
    """The reply line `fit` measures for that scalar's series, its name `length` characters long."""
    name = "s" * length
    capture = _named(folder / str(length), name)
    reply = mcp_server.call_tool(mcp_server.Source(capture), 1, {"name": "get_series", "arguments": {"name": name, "kind": "scalar"}})
    assert reply["result"]["isError"] is False
    return len(mcp_server._line(reply)) + 1


def test_an_answer_at_the_cap_holds_to_it_on_the_2026_revision_too(tmp_path):
    """A series whose answer `fit` measures at 40 bytes under the cap (its scalar's name is made that long) is
    shown whole on a handshake connection and, on a 2026-07-28 one, where the SDK's envelope adds 155 bytes, is cut
    further so that its line still holds to `MAX_ANSWER_BYTES`."""
    a, b = _measured(tmp_path, 1000), _measured(tmp_path, 2000)
    slope = (b - a) / 1000
    length = 1000 + int((mcp_server.MAX_ANSWER_BYTES - 40 - a) / slope)
    measured = _measured(tmp_path, length)
    assert mcp_server.MAX_ANSWER_BYTES - 155 < measured <= mcp_server.MAX_ANSWER_BYTES, measured
    capture = tmp_path / str(length) / "n.jsonl"
    asked = {"name": "get_series", "arguments": {"name": "s" * length, "kind": "scalar"}}
    for meta in (None, MODERN):
        (tmp_path / f"cwd-{meta is None}").mkdir()
        client = Client(capture, cwd=tmp_path / f"cwd-{meta is None}", log=tmp_path / f"server-{meta is None}.log")
        try:
            if meta is None:
                client.initialize()
            reply, _ = _ask(client, 1, "tools/call", {**asked, **({"_meta": meta} if meta else {})})  # `read` holds the cap
            answer = json.loads(reply["result"]["content"][0]["text"])
            assert ("truncated" in answer or answer.get("stride", 1) > 1) == (meta is not None), answer.keys()
            assert client.close() == 0
        finally:
            client.kill()
