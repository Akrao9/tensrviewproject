"""A client that writes its requests and closes its input at once gets every answer before the server stops.

A script that pipes lines into the server (`printf ... | tensorquill-mcp PATH`, as `packaging/smoke.sh` and
`packaging/installed_pair.py` do) closes the server's input as soon as the lines are written. The specification
reads a closed input as the client's shutdown, and the MCP SDK then cancels whatever it is still answering, so on
the SDK alone such a script lost the answers still being worked on: with initialize, notifications/initialized
and tools/list piped, tools/list was answered in 3 of 20 runs (an Apple M1 Pro, Dec 4, 2026). The hand-written
server answered every line it had read. `serve` holds the end of the input back from the SDK until each request
read before it is answered, for at most `ANSWER_WAIT_SECONDS`.

Needs the `mcp` package and is skipped without it.
"""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from test_mcp_server import child_env
from test_mcp_wire_fixture import CAPTURE

HELLO = [{"jsonrpc": "2.0", "id": 1, "method": "initialize",
          "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "piped", "version": "0"}}},
         {"jsonrpc": "2.0", "method": "notifications/initialized"}]


def _piped(messages: list[dict], tmp_path) -> tuple[list[dict], int]:
    done = subprocess.run([sys.executable, "-m", "tensorquill.mcp_server", str(CAPTURE)],
                          input="".join(json.dumps(message) + "\n" for message in messages), capture_output=True, text=True,
                          cwd=tmp_path, env=child_env(), timeout=120)
    return [json.loads(line) for line in done.stdout.splitlines()], done.returncode


@pytest.mark.parametrize("attempt", range(5))
def test_every_request_piped_before_the_input_closes_is_answered(attempt, tmp_path):
    pytest.importorskip("mcp")
    calls = [{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_series", "arguments": {"name": "loss"}}},
             {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
             {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "compare_runs", "arguments": {"runs": ["wire", "twin"]}}},
             {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "list_incidents", "arguments": {}}}]
    replies, code = _piped(HELLO + calls, tmp_path)
    assert code == 0
    assert sorted(reply["id"] for reply in replies) == [1, 2, 3, 4, 5]
    assert all("result" in reply and not reply["result"].get("isError") for reply in replies), replies


def test_a_request_the_client_cancelled_is_not_waited_for(tmp_path):
    """A request cancelled by the client is never answered (the SDK's rule), and the server does not wait for it."""
    pytest.importorskip("mcp")
    calls = [{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_incidents", "arguments": {}}},
             {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 2}},
             {"jsonrpc": "2.0", "id": 3, "method": "tools/list"}]
    replies, code = _piped(HELLO + calls, tmp_path)
    assert code == 0 and {1, 3} <= {reply["id"] for reply in replies} <= {1, 2, 3}
