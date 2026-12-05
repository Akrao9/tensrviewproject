"""Writes this folder: two small captures under records/ and wire.json, what the MCP server answered over
its standard input and output to a fixed list of requests on them.

    python sdk/tests/fixtures/mcp_wire/make_wire.py

wire.json was first written on Dec 4, 2026 from the hand-written JSON-RPC server, before the server moved
onto the MCP Python SDK, and test_mcp_wire_fixture.py holds the server to it: that is the proof the move
left the tool list and the six tools' answers as they were. Writing it again records whatever server this
checkout has. Do that only on purpose (a tool's answer changed by design), and read the diff before keeping it.

The records are made here, by rule, and never read from a run. In wire.json the folder's absolute path is
written as <FIXTURE> and the package version as <VERSION>, so the file is the same in every checkout.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "src"
RECORDS = HERE / "records"
CAPTURE = RECORDS / "wire.rank0.jsonl"


def dense(run: str, steps: int, spike: tuple[int, str, float] | None) -> list[dict]:
    """Step records of a small dense model; `spike=(step, parameter, factor)` multiplies that parameter's
    gradient norm at that one step."""
    out = []
    for step in range(steps):
        wobble = 1.0 + 0.05 * math.sin(step * 0.7)
        grads = {f"blocks.{block}.weight": 0.2 * wobble * (block + 1) for block in range(3)}
        if spike is not None and step == spike[0]:
            grads[spike[1]] *= spike[2]
        out.append({
            "schema_version": 1, "run_id": run, "rank": 0, "attempt": 1, "step": step, "ts": 1.7e9 + step,
            "layers": {f"blocks.{block}": {stat: wobble * (i + 1) for i, stat in enumerate(("mean", "std", "abs_max", "zero_frac"))}
                       for block in range(3)},
            "grad_norm": math.sqrt(sum(v * v for v in grads.values())), "grad_norms": grads,
            "lr": [1e-3], "scalars": {"loss": 2.0 * wobble},
        })
    return out


def call(tool: str, **arguments) -> dict:
    return {"method": "tools/call", "params": {"name": tool, "arguments": arguments}}


# Each request in order, with its id; the ids matter, since an answer is cut to fit a line that holds its id.
REQUESTS = [
    {"method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "wire", "version": "0"}}},
    {"method": "tools/list"},
    call("list_incidents"),
    call("get_incident", id="grad_spike@40"),
    call("get_series", name="blocks.1.weight", kind="parameter"),
    call("get_series", name="loss", start=30, end=50),
    call("get_all_ranks_status"),  # an error on one rank's capture, which is an answer too
    call("list_runs"),
    call("compare_runs", runs=["wire", "twin"]),
    call("pause_run"),  # an unknown tool
    call("get_series", name="loss", layer=3),  # an unknown argument
    call("get_series", name="loss", max_points="many"),  # an argument of the wrong type
    call("list_incidents", limit="ten"),  # the same, on another tool
]


def requests() -> list[dict]:
    return [{"jsonrpc": "2.0", "id": n, **request} for n, request in enumerate(REQUESTS, 1)]


def normalize(reply: dict, folder: Path, version: str) -> dict:
    """The reply with the folder's absolute path, the package version and the time a comparison was made
    (`written_at_ms`, the one clock reading in these answers) written as placeholders."""
    text = json.dumps(reply, ensure_ascii=False).replace(json.dumps(str(folder))[1:-1], "<FIXTURE>")
    reply = json.loads(text)
    for block in reply.get("result", {}).get("content", []):
        block["text"] = re.sub(r'"written_at_ms":\d+', '"written_at_ms":"<TIME>"', block["text"])
    info = reply.get("result", {}).get("serverInfo")
    if isinstance(info, dict) and info.get("version") == version:
        info["version"] = "<VERSION>"
    return reply


def write_records() -> None:
    RECORDS.mkdir(exist_ok=True)
    for run, spike in (("wire", (40, "blocks.1.weight", 60.0)), ("twin", None)):
        lines = "".join(json.dumps(record) + "\n" for record in dense(run, 80, spike))
        (RECORDS / f"{run}.rank0.jsonl").write_text(lines, encoding="utf-8")


def ask(capture: Path) -> list[dict]:
    """The replies of `python -m tensorquill.mcp_server CAPTURE` to REQUESTS, each sent once the one before
    it is answered; `notifications/initialized` follows the reply to `initialize`."""
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    process = subprocess.Popen([sys.executable, "-m", "tensorquill.mcp_server", str(capture)], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, cwd=capture.parent)
    replies = []
    try:
        for request in requests():
            process.stdin.write(json.dumps(request).encode() + b"\n")
            process.stdin.flush()
            replies.append(json.loads(process.stdout.readline()))
            if request["method"] == "initialize":
                process.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
                process.stdin.flush()
    finally:
        process.stdin.close()
        process.wait(30)
        process.stdout.close()
    return replies


def main() -> None:
    write_records()
    sys.path.insert(0, str(SRC))
    from tensorquill import __version__

    replies = [normalize(reply, RECORDS, __version__) for reply in ask(CAPTURE)]
    (HERE / "wire.json").write_text(json.dumps({"requests": requests(), "replies": replies}, indent=1, ensure_ascii=False) + "\n",
                                    encoding="utf-8")


if __name__ == "__main__":
    main()
