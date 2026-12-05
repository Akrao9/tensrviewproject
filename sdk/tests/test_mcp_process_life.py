"""How the MCP server's process ends, since it runs on the MCP SDK (Dec 4, 2026; lane M, after review).

`call_tool` runs on a daemon thread of its own, so that the process can end while a tool is still running:

- once the client has closed its input and `ANSWER_WAIT_SECONDS` have passed with a request still being answered
  (a tool that hangs, say), the SDK answers it with its error "Connection closed" (-32000), and the server writes
  one line on standard error naming those ids and exits with code 1, with no traceback; with every request
  answered it exits 0 at once;
- SIGINT during a long call ends the process within a second or two (exit code 0, nothing printed), as the
  hand-written server did, and a KeyboardInterrupt raised inside a tool ends it the same way.

This matters for the remote recipe (MCP over SSH): a dropped pipe must not leave a server running behind it.
The child interpreter replaces one tool's handler (to sleep) and may shorten `ANSWER_WAIT_SECONDS`. Needs the
`mcp` package (2.3 or later) and is skipped without it.
"""
from __future__ import annotations

import json
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from test_mcp_server import child_env, needs_mcp
from test_mcp_wire_fixture import CAPTURE

HELLO = [{"jsonrpc": "2.0", "id": 1, "method": "initialize",
          "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "life", "version": "0"}}},
         {"jsonrpc": "2.0", "method": "notifications/initialized"}]


def call(request_id, name: str = "list_incidents", **arguments) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "method": "tools/call", "params": {"name": name, "arguments": arguments}}


def child(handler: str, wait: float | None = None) -> list[str]:
    """The server's command line, with list_incidents's handler replaced by `handler` (the body of a function of
    `source` and `arguments` that ends by returning `original(source, arguments)`), and `ANSWER_WAIT_SECONDS` set
    to `wait` when given. `state` and `lock` are there for a handler to count with."""
    code = textwrap.dedent("""
        import sys, threading, time
        from tensorquill import mcp_server
        original = mcp_server._HANDLERS["list_incidents"]
        state = {"running": 0, "most": 0}
        lock = threading.Lock()
        def handler(source, arguments):
        %s
        mcp_server._HANDLERS["list_incidents"] = handler
        if %r is not None:
            mcp_server.ANSWER_WAIT_SECONDS = %r
        sys.argv = ["tensorquill-mcp", *sys.argv[1:]]
        mcp_server.main()
    """) % (textwrap.indent(textwrap.dedent(handler), "    "), wait, wait)
    return [sys.executable, "-c", code, str(CAPTURE)]


def lines(messages: list[dict]) -> bytes:
    return "".join(json.dumps(message) + "\n" for message in messages).encode()


def piped(command: list[str], messages: list[dict], tmp_path, timeout: float = 120) -> tuple[list[dict], str, int, float]:
    """Write `messages` and close the input at once; the replies, standard error, exit code and seconds taken."""
    began = time.monotonic()
    done = subprocess.run(command, input=lines(messages), capture_output=True, cwd=tmp_path, env=child_env(), timeout=timeout)
    return [json.loads(line) for line in done.stdout.decode().splitlines()], done.stderr.decode(), done.returncode, time.monotonic() - began


def test_a_tool_that_never_returns_ends_the_process_once_the_wait_after_the_input_is_over(tmp_path):
    needs_mcp()
    replies, stderr, code, took = piped(child("time.sleep(600)\nreturn original(source, arguments)", wait=2.0),
                                        HELLO + [call(2), {"jsonrpc": "2.0", "id": 3, "method": "tools/list"}], tmp_path)
    assert code == 1 and took < 30, (code, took, stderr[-1500:])
    assert [(reply["id"], "result" in reply) for reply in sorted(replies, key=lambda reply: reply["id"])] == [(1, True), (2, False), (3, True)]
    assert next(reply for reply in replies if reply["id"] == 2)["error"]["code"] == -32000
    assert "Traceback" not in stderr
    [said] = stderr.strip().splitlines()[-1:]
    assert said.startswith("tensorquill: the client closed its input") and said.rsplit(": ", 1)[-1] == "2", said


def test_a_keyboard_interrupt_inside_a_tool_ends_the_server_quietly(tmp_path):
    needs_mcp()
    replies, stderr, code, took = piped(child("raise KeyboardInterrupt"), HELLO + [call(2)], tmp_path)
    assert code == 0 and "Traceback" not in stderr and took < 30, (code, stderr[-1500:])
