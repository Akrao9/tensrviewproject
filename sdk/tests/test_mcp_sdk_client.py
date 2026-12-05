"""The MCP server against the MCP Python SDK's own client, and the protocol revisions it answers.

Since the server moved onto the SDK's low-level `Server` (lane M of the wave-1 build, Dec 4, 2026), one process
serves both eras of the protocol: the `initialize` handshake of the revisions up to 2025-11-25, and the
2026-07-28 revision, in which every request carries its own version and there is no handshake. What these
tests hold:

- the SDK's `Client` in its default mode (it probes with `server/discover` and falls back to `initialize`)
  lists the six tools and gets each tool's answer as the fixture of `test_mcp_wire_fixture.py` holds it,
  on the 2026-07-28 revision, which it settles on;
- a client that speaks only the 2026-07-28 revision does the same, with no handshake;
- `initialize` offering 2025-11-25 or 2025-06-18 is answered with that revision, and one offering a revision
  the server does not know is answered with the newest handshake revision it has.

They need the `mcp` package (the `mcp` extra) and are skipped without it; the plain CI jobs do not install it.
The SDK's client is asynchronous: each test runs it under `anyio.run`, so no pytest plugin is needed.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from test_mcp_server import TOOLS, child_env
from test_mcp_wire_fixture import CAPTURE, WIRE, differences


def _calls() -> list[tuple[dict, dict]]:
    """Each `tools/call` of the fixture that a tool answers (an unknown tool is a protocol error, apart)."""
    return [(request["params"], reply) for request, reply in zip(WIRE["requests"], WIRE["replies"])
            if request["method"] == "tools/call" and "result" in reply]


def _with_the_sdks_client(mode: str, cwd: Path) -> dict:
    """List the tools and call each of the fixture's calls through `mcp.Client` in `mode`, over a child
    process's standard input and output. The texts are normalized as the fixture's are."""
    pytest.importorskip("mcp")
    import anyio
    from mcp import Client, StdioServerParameters
    from mcp.shared.exceptions import MCPError

    server = StdioServerParameters(command=sys.executable, args=["-m", "tensorquill.mcp_server", str(CAPTURE)],
                                   env=child_env(), cwd=str(cwd))

    async def session() -> dict:
        seen: dict = {"answers": []}
        async with Client(server, mode=mode) as client:
            seen["version"] = client.protocol_version
            seen["instructions"] = client.instructions
            if mode != "auto":  # a client pinned to a revision makes up its discovery result: ask for the real one
                assert seen["instructions"] is None
                seen["instructions"] = (await client.session.send_discover(mode))["instructions"]
            listed = await client.list_tools()
            seen["tools"] = [tool.model_dump(by_alias=True, mode="json", exclude_none=True) for tool in listed.tools]
            for params, _ in _calls():
                result = await client.call_tool(params["name"], params["arguments"])
                seen["answers"].append(result.model_dump(by_alias=True, mode="json", exclude_none=True))
            try:
                await client.call_tool("pause_run", {})
            except MCPError as error:
                seen["unknown"] = {"code": error.error.code, "message": error.error.message}
        return seen

    return anyio.run(session)


def _check(seen: dict) -> None:
    assert [tool["name"] for tool in seen["tools"]] == TOOLS
    assert seen["tools"] == WIRE["replies"][1]["result"]["tools"]
    assert seen["instructions"] == WIRE["replies"][0]["result"]["instructions"]
    for answer, (params, reply) in zip(seen["answers"], _calls(), strict=True):
        expected = reply["result"]
        assert answer["content"] == [{"type": "text", "text": answer["content"][0]["text"]}]
        assert not differences({"result": {"content": expected["content"]}}, {"result": {"content": answer["content"]}}), params
        assert answer["isError"] is expected["isError"], params
        assert "structuredContent" not in answer
    assert seen["unknown"] == WIRE["replies"][9]["error"]


def test_the_sdks_client_in_its_default_mode_lists_the_six_tools_and_gets_each_answer(tmp_path):
    seen = _with_the_sdks_client("auto", tmp_path)
    assert seen["version"] == "2026-07-28"  # the probe found a server of that revision: no fall back
    _check(seen)


def test_a_client_of_the_2026_07_28_revision_only_lists_the_six_tools_and_gets_each_answer(tmp_path):
    seen = _with_the_sdks_client("2026-07-28", tmp_path)
    assert seen["version"] == "2026-07-28"
    _check(seen)


def _hello(version: str | None, tmp_path: Path) -> dict:
    """The reply to one `initialize`, written by hand on the server's standard input."""
    pytest.importorskip("mcp")
    params = {"capabilities": {}, "clientInfo": {"name": "test", "version": "0"}, **({"protocolVersion": version} if version else {})}
    line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": params}).encode() + b"\n"
    done = subprocess.run([sys.executable, "-m", "tensorquill.mcp_server", str(CAPTURE)], input=line, capture_output=True,
                          cwd=tmp_path, env=child_env(), timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    [reply] = [json.loads(text) for text in done.stdout.splitlines()]
    assert reply["id"] == 1, reply
    return reply


@pytest.mark.parametrize("version", ["2025-11-25", "2025-06-18"])
def test_initialize_offering_a_handshake_revision_is_answered_with_that_revision(version, tmp_path):
    result = _hello(version, tmp_path)["result"]
    assert result["protocolVersion"] == version
    assert result["capabilities"] == {"tools": {"listChanged": False}}
    assert result["serverInfo"]["name"] == "tensorquill" and result["instructions"] == WIRE["replies"][0]["result"]["instructions"]


def test_initialize_offering_an_unknown_revision_is_answered_with_the_newest_handshake_revision(tmp_path):
    """The specification's counter-offer: the server's newest handshake revision, which a client that cannot
    speak it then leaves. The hand-written server answered 2025-06-18 here."""
    assert _hello("2099-01-01", tmp_path)["result"]["protocolVersion"] == "2025-11-25"
