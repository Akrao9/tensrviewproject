"""How the MCP server's process ends, since it runs on the MCP SDK (Dec 4, 2026; lane M, after review).

`call_tool` runs on a daemon thread of its own, so that the process can end while a tool is still running:

- once the client has closed its input and `ANSWER_WAIT_SECONDS` have passed with a request still being answered
  (a tool that hangs, say), the SDK answers it with its error "Connection closed" (-32000), and the server writes
  one line on standard error naming those ids and exits with code 1, with no traceback; with every request
  answered it exits 0 at once;
- SIGINT during a long call ends the process within a second or two (exit code 0, nothing printed), as the
  hand-written server did, and a KeyboardInterrupt raised inside a tool ends it the same way.

This matters for the remote recipe (MCP over SSH): a dropped pipe must not leave a server running behind it.
Also held here, from the review of 1004a4d0 (its tests moved in): a client that closes its end of the server's
output ends the server quietly with code 0; text a tool prints on stdout never reaches the client; and tool calls
run one at a time.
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


def test_ctrl_c_during_a_long_call_ends_the_server(tmp_path):
    """SIGINT while a tool runs (it sleeps 30 s): the process ends within a few seconds, with code 0 as the
    hand-written server did. On 1004a4d0 it lived until the tool returned, and for ever with one that does not."""
    needs_mcp()
    process = subprocess.Popen(child("time.sleep(30)\nreturn original(source, arguments)"), stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=tmp_path, env=child_env())
    try:
        process.stdin.write(lines(HELLO[:1]))
        process.stdin.flush()
        assert json.loads(process.stdout.readline())["id"] == 1
        process.stdin.write(lines(HELLO[1:] + [call(2)]))
        process.stdin.flush()
        time.sleep(1.5)  # the call is on its thread
        process.send_signal(signal.SIGINT)
        began = time.monotonic()
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            pass
        assert process.poll() == 0, f"code {process.poll()} {time.monotonic() - began:.0f} s after SIGINT"
        assert b"Traceback" not in process.stderr.read()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(20)
        for stream in (process.stdin, process.stdout, process.stderr):
            stream.close()


def test_a_client_that_closes_its_end_of_the_output_ends_the_server_quietly(tmp_path):
    """The BrokenPipeError comes out of anyio's task groups as an exception group: on 1004a4d0 that was exit code 1
    and a long traceback; the hand-written server ended with code 0 and printed nothing."""
    needs_mcp()
    process = subprocess.Popen([sys.executable, "-m", "tensorquill.mcp_server", str(CAPTURE)], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=tmp_path, env=child_env())
    try:
        process.stdout.close()
        _, stderr = process.communicate(lines(HELLO + [call(2)]), timeout=60)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(20)
    assert process.returncode == 0 and b"Traceback" not in stderr, stderr.decode()[-1500:]


def test_text_a_tool_prints_on_stdout_never_reaches_the_client(tmp_path):
    """The SDK points descriptor 1 at standard error while it serves and back at the client's pipe when it stops,
    without flushing `sys.stdout`: on 1004a4d0 a `print` in a tool (block-buffered on a pipe) reached the client
    after the last reply, a line that is not JSON-RPC."""
    needs_mcp()
    replies, stderr, code, _ = piped(child('print("A STRAY LINE")\nreturn original(source, arguments)'),
                                     HELLO + [call(2), {"jsonrpc": "2.0", "id": 3, "method": "tools/list"}], tmp_path)
    assert code == 0 and sorted(reply["id"] for reply in replies) == [1, 2, 3], stderr[-1500:]
    assert "A STRAY LINE" in stderr


def test_tool_calls_run_one_at_a_time(tmp_path):
    """Five calls piped at once, each counting the calls running beside it: never more than one."""
    needs_mcp()
    handler = """
        with lock:
            state["running"] += 1
            state["most"] = max(state["most"], state["running"])
        time.sleep(0.5)
        with lock:
            state["running"] -= 1
        if arguments.get("rank") == 99:
            sys.stderr.write("MOST %d\\n" % state["most"])
        return original(source, {})
    """
    calls = [call(n) for n in range(2, 6)] + [call(6, rank=99)]
    replies, stderr, code, _ = piped(child(handler), HELLO + calls, tmp_path)
    assert code == 0 and sorted(reply["id"] for reply in replies) == [1, 2, 3, 4, 5, 6], stderr[-1500:]
    assert "MOST 1\n" in stderr, stderr[-1500:]
