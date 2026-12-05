"""Lines that are not JSON-RPC requests the MCP SDK can read, on the server's real wire (Dec 4, 2026, after review).

The SDK's stdio transport drops a line it cannot read as a JSON-RPC message, so a client that sent one with an id
waited for its timeout. The server answers those it can, before the SDK sees them, as the hand-written server did
and with its words: a line that is not JSON gets -32700 with a null id (the specification's ParseError); a message
that is not an object, or a batch (which revision 2025-06-18 removed), -32600 with a null id; a request with an id
and no `"jsonrpc": "2.0"` or no `method`, -32600 with that id; `params` that are not an object, -32602 with that
id. An empty line, a malformed notification and a reply to nothing get no answer, as before.

Not answered, and held here as not answered: a request whose id is null, a fraction or a bool. The SDK reads each
as a notification and keeps no id, so nothing past its transport can answer it; the hand-written server answered
-32600 (null, the fraction echoed, null). Needs the `mcp` package (2.3 or later) and is skipped without it.
"""
from __future__ import annotations

import json
import subprocess
import sys

from test_mcp_server import child_env, needs_mcp
from test_mcp_wire_fixture import CAPTURE

HELLO = [{"jsonrpc": "2.0", "id": 1, "method": "initialize",
          "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "lines", "version": "0"}}},
         {"jsonrpc": "2.0", "method": "notifications/initialized"}]

# Each line and the error it gets: (code, id, the start of the message), or None for no answer.
LINES = [
    (b"{not json", (-32700, None, "Parse error: the line is not JSON")),
    (b"[" * 100_000 + b"]" * 100_000, (-32700, None, "Parse error: the line is not JSON")),
    (b'"text"', (-32600, None, "A message must be a JSON object.")),
    (b"[]", (-32600, None, "A batch is not accepted")),
    (b'[{"jsonrpc":"2.0","id":8,"method":"ping"}]', (-32600, None, "A batch is not accepted")),
    (b'{"id":5,"method":"ping"}', (-32600, 5, 'A request needs "jsonrpc": "2.0".')),
    (b'{"jsonrpc":"2.0","id":"six","method":"tools/call","params":[]}', (-32602, "six", "`params` must be an object.")),
    (b'{"jsonrpc":"2.0","id":7}', (-32600, 7, "A request needs a `method`.")),
    (b"", None),
    (b'{"jsonrpc":"2.0","method":"notifications/cancelled","params":[]}', None),
    (b'{"jsonrpc":"2.0","id":9,"result":{}}', None),
    (b'{"jsonrpc":"2.0","id":null,"method":"ping"}', None),
    (b'{"jsonrpc":"2.0","id":1.5,"method":"ping"}', None),
    (b'{"jsonrpc":"2.0","id":true,"method":"ping"}', None),
]


def test_each_line_that_is_not_a_readable_request_gets_its_error_or_nothing_and_the_server_goes_on(tmp_path):
    needs_mcp()
    process = subprocess.Popen([sys.executable, "-m", "tensorquill.mcp_server", str(CAPTURE)], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=tmp_path, env=child_env())
    try:
        def send(line: bytes) -> None:
            process.stdin.write(line + b"\n")
            process.stdin.flush()

        send(json.dumps(HELLO[0]).encode())
        assert json.loads(process.stdout.readline())["id"] == 1
        send(json.dumps(HELLO[1]).encode())
        for n, (line, expected) in enumerate(LINES):
            send(line)
            send(json.dumps({"jsonrpc": "2.0", "id": f"after-{n}", "method": "ping"}).encode())
            replies = []
            while True:
                reply = json.loads(process.stdout.readline())
                replies.append(reply)
                if reply.get("id") == f"after-{n}":
                    break
            got = [(r["error"]["code"], r["id"], r["error"]["message"]) for r in replies[:-1]]
            if expected is None:
                assert got == [], (line[:80], got)
            else:
                [(code, request_id, message)] = got or [(None, None, "")]
                assert (code, request_id) == expected[:2] and message.startswith(expected[2]), (line[:80], got)
        process.stdin.close()
        assert process.wait(30) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(30)
        process.stdout.close()
        if not process.stdin.closed:
            process.stdin.close()
