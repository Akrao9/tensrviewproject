"""Faults found in review of the MCP server on the MCP Python SDK (tip 1004a4d0), each shown through a real server process.

Each test runs the server as `python -m tensorquill.mcp_server` does, from a child interpreter that first replaces one
tool's handler (to sleep, print or record how many calls run at once) and may shorten `ANSWER_WAIT_SECONDS`. All of
them but the last fail on the tip reviewed; the last holds a claim of the lane (one call at a time) that no test held.
They need the `mcp` package and are skipped without it.
"""
from __future__ import annotations

import json
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from test_mcp_server import child_env
from test_mcp_wire_fixture import CAPTURE

HELLO = [{"jsonrpc": "2.0", "id": 1, "method": "initialize",
          "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "review", "version": "0"}}},
         {"jsonrpc": "2.0", "method": "notifications/initialized"}]
LIST = {"jsonrpc": "2.0", "id": 3, "method": "tools/list"}


def _call(request_id: int) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "method": "tools/call", "params": {"name": "list_incidents", "arguments": {}}}


def _child(handler: str, wait: float | None = None) -> list[str]:
    """The server's command line, with list_incidents's handler replaced by `handler` (the body of a function of
    `source` and `arguments` that ends by returning `original(source, arguments)`)."""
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


def _lines(messages: list[dict]) -> bytes:
    return "".join(json.dumps(message) + "\n" for message in messages).encode()


def _run(command: list[str], messages: list[dict], tmp_path, timeout: float = 120) -> tuple[list[str], str, int, float]:
    began = time.monotonic()
    done = subprocess.run(command, input=_lines(messages), capture_output=True, cwd=tmp_path, env=child_env(), timeout=timeout)
    return done.stdout.decode().splitlines(), done.stderr.decode(), done.returncode, time.monotonic() - began


def test_a_cancel_notification_whose_request_id_is_not_an_id_does_not_stop_the_server(tmp_path):
    """`relay` crosses `params.requestId` off a set, and a list or an object cannot be hashed: the TypeError ends the
    task group, the server exits with code 1 and a traceback, and the requests after it are never answered. The
    hand-written server ignored any notification."""
    pytest.importorskip("mcp")
    for bad in ([1], {"a": 1}):
        messages = HELLO + [{"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": bad}}, LIST]
        lines, stderr, code, _ = _run([sys.executable, "-m", "tensorquill.mcp_server", str(CAPTURE)], messages, tmp_path)
        assert code == 0 and sorted(json.loads(line)["id"] for line in lines) == [1, 3], (bad, code, stderr[-1500:])


def test_text_a_tool_prints_on_stdout_never_reaches_the_client(tmp_path):
    """The SDK points descriptor 1 at standard error while it serves and back at the client's pipe when it stops,
    without flushing `sys.stdout`. A `print` in a tool (block-buffered on a pipe) is flushed at exit, onto the
    restored pipe, after the last reply: the client reads a line that is not JSON-RPC. The hand-written server set
    `sys.stdout = sys.stderr` for the whole run."""
    pytest.importorskip("mcp")
    lines, stderr, code, _ = _run(_child('print("A STRAY LINE")\nreturn original(source, arguments)'), HELLO + [_call(2), LIST], tmp_path)
    assert code == 0, stderr[-1500:]
    assert all(line.startswith("{") for line in lines), lines[-1:]


def test_a_client_that_closes_its_end_of_the_output_ends_the_server_quietly(tmp_path):
    """`main` catches BrokenPipeError to end quietly when the client goes away; under the SDK the error comes out of
    anyio's task group as an ExceptionGroup, which that clause does not match: exit code 1 and a long traceback on
    standard error (the hand-written server ended with code 0 and printed nothing)."""
    pytest.importorskip("mcp")
    process = subprocess.Popen([sys.executable, "-m", "tensorquill.mcp_server", str(CAPTURE)], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=tmp_path, env=child_env())
    try:
        process.stdout.close()
        _, stderr = process.communicate(_lines(HELLO + [_call(2)]), timeout=60)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(20)
    assert process.returncode == 0 and b"Traceback" not in stderr, stderr.decode()[-1500:]


def test_ctrl_c_during_a_long_call_ends_the_server(tmp_path):
    """SIGINT while a tool runs: asyncio cancels the SDK's tasks, but `anyio.to_thread.run_sync` waits for the
    worker thread, so the process lives until the tool returns, and for ever when it does not (a second SIGINT does
    not help). The hand-written server ended within a second. Here the tool sleeps 30 s."""
    pytest.importorskip("mcp")
    process = subprocess.Popen(_child("time.sleep(30)\nreturn original(source, arguments)"), stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=tmp_path, env=child_env())
    try:
        process.stdin.write(_lines(HELLO))
        process.stdin.flush()
        assert json.loads(process.stdout.readline())["id"] == 1
        process.stdin.write(_lines([_call(2)]))
        process.stdin.flush()
        time.sleep(1.5)  # the call is in its worker thread
        process.send_signal(signal.SIGINT)
        began = time.monotonic()
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            pass
        assert process.poll() is not None, f"still running {time.monotonic() - began:.0f} s after SIGINT"
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(20)
        process.stdin.close()
        process.stdout.close()


def test_a_cancel_naming_the_id_as_a_string_is_not_waited_for(tmp_path):
    """The SDK matches a cancel's `requestId` to a request's id as text (`coerce_request_id`), so a cancel of "2"
    stops request 2 and it is never answered; `relay` crosses off the exact value only, so after the input ends the
    server waits the whole `ANSWER_WAIT_SECONDS` (60 s in the product) for an answer that cannot come. Here the
    wait is 20 s and the tool takes 2 s."""
    pytest.importorskip("mcp")
    messages = HELLO + [_call(2), {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": "2"}}]
    lines, stderr, code, took = _run(_child("time.sleep(2)\nreturn original(source, arguments)", wait=20.0), messages, tmp_path)
    assert code == 0, stderr[-1500:]
    assert took < 15, f"the server ended {took:.1f} s after it started"


def test_tool_calls_run_one_at_a_time(tmp_path):
    """The lane's claim that call_tool runs one call at a time, which no test held (the lock removed, every test of
    the MCP server passed). Passes on the tip."""
    pytest.importorskip("mcp")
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
    calls = [_call(n) for n in range(2, 6)] + [{"jsonrpc": "2.0", "id": 6, "method": "tools/call",
                                                "params": {"name": "list_incidents", "arguments": {"rank": 99}}}]
    lines, stderr, code, _ = _run(_child(handler), HELLO + calls, tmp_path)
    assert code == 0 and sorted(json.loads(line)["id"] for line in lines) == [1, 2, 3, 4, 5, 6], stderr[-1500:]
    assert "MOST 1\n" in stderr, stderr[-1500:]
