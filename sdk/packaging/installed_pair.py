"""Install a built tensorquill wheel and a built tensorquill-server wheel together, and check that they work as one.

    python packaging/installed_pair.py --server-wheel <tensorquill_server-*.whl> --sdk-wheel <tensorquill-*.whl>
    python packaging/installed_pair.py --server-wheel <folder of server wheels> --sdk-wheel <tensorquill-*.whl>

Given a folder, pip chooses among the server wheels in it (--find-links), as it would among those on an index.

Optional: --python <interpreter that makes the virtual environment> (default: the one running this),
--torch-index-url <url> (torch is installed from there first, such as PyTorch's CPU index), --work <folder>
(default: a new temporary folder) and --keep (leave the folder; it is deleted otherwise).

Standard library only, Python 3.10 or later. In a fresh virtual environment in a folder outside any checkout, with
no TENSORQUILL_* variable, PYTHONPATH or PYTHONHOME passed on, it installs the server wheel and the SDK wheel with
the torch, server, flight and mcp extras and no --no-deps, so that pip itself must find the SDK's server extra's
tensorquill-server range met by the server wheel given (from a folder, by the one pip chose there, with no index for it). Then, from a folder of its own:

1. the package imported is the installed one, and the binary it would start (judge.find_binary) is the one the
   server wheel put beside the interpreter;
2. python -m tensorquill --help;
3. a 30-step capture of a small model on the CPU, eager, with tensorquill.init;
4. python -m tensorquill <the records file>, which writes the evidence beside it;
5. the binary's protocol (tensorquill-server protocol) is the SDK's (judge.PROTOCOL);
6. python -m tensorquill serve --records <the records folder>: the protocol check passes, the read API's
   /v1/status says the judge's intake is on and gives the same protocol, and the rank's report read through
   /v1/runs/<run>/ranks/0/report is current through the last step of the file; then SIGTERM, and serve must
   exit 0 within 60 s;
7. tensorquill-mcp on the records file answers initialize and tools/list over standard input and output.

It exits 1 at the first step that fails, saying which and why, and 0 after the last. A server wheel of another
protocol than the SDK's fails at step 5, and at step 6 if step 5 were taken out. Not checked: a GPU, torch.compile,
streaming over Flight, and anything a platform without a server wheel (the fallback wheel) does.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve()
# The checkout this file is in, when it is in one (sdk/packaging/); copied alone into a container it is in none.
CHECKOUT = HERE.parents[2] if len(HERE.parents) > 2 and (HERE.parents[1] / "pyproject.toml").is_file() else None
RUN = "installed-pair"
EXTRAS = "torch,server,flight,mcp"
STEPS = 30

CAPTURE = """
import torch
from torch import nn

import tensorquill

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 1))
session = tensorquill.init(model, run_id=%r, every=10)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
for _ in range(%d):
    x = torch.randn(64, 16)
    loss = (model(x) - x.sum(dim=1, keepdim=True)).pow(2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
session.close()
""" % (RUN, STEPS)

WHERE = """
import json, sys
import tensorquill
from tensorquill import judge
from importlib import metadata
wheel = metadata.distribution("tensorquill-server").read_text("WHEEL") or ""
versions = {name: metadata.version(name) for name in ("tensorquill", "tensorquill-server", "torch", "pyarrow")}
print(json.dumps({"file": tensorquill.__file__, "protocol": judge.PROTOCOL, "binary": judge.find_binary(), "versions": versions,
                  "server": sorted(line.split(":", 1)[1].strip() for line in wheel.splitlines() if line.startswith("Tag:"))}))
"""


class Failed(Exception):
    pass


def say(text: str) -> None:
    print(f"installed_pair: {text}", flush=True)


def run(command: list, env: dict, cwd: Path, what: str, timeout: float = 1800, stdin: str | None = None) -> str:
    done = subprocess.run([str(part) for part in command], env=env, cwd=cwd, input=stdin, capture_output=True,
                          text=True, timeout=timeout)
    if done.returncode != 0:
        raise Failed(f"{what}: exit status {done.returncode}\n{done.stdout}\n{done.stderr}")
    return done.stdout


def inside(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
        return True
    except ValueError:
        return False


def clean_env(work: Path) -> dict:
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("TENSORQUILL") and key not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env["XDG_STATE_HOME"] = str(work / "state")
    env["XDG_CACHE_HOME"] = str(work / "cache")
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    return env


def get(address: str, path: str) -> tuple:
    host, port = address.rsplit(":", 1)
    connection = http.client.HTTPConnection(host, int(port), timeout=10)
    try:
        connection.putrequest("GET", path, skip_host=True, skip_accept_encoding=True)
        connection.putheader("Host", address)
        connection.endheaders()
        response = connection.getresponse()
        body = response.read()
    finally:
        connection.close()
    return response.status, (json.loads(body) if body else None)


def serve_and_read(python: Path, env: dict, proj: Path, records: Path, protocol: int, last: int) -> str:
    """Step 6: serve on the records folder, the rank judged through the read API, then a clean stop."""
    command = [str(python), "-m", "tensorquill", "serve", "--records", str(records), "--store", str(proj / "store"),
               "--http-listen", "127.0.0.1:0", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3",
               "--judge-interval", "0.3"]
    process = subprocess.Popen(command, env=env, cwd=proj, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out: list = []
    err: list = []
    found: list = []
    started = threading.Event()

    def keep(stream, into, stdout):
        for line in iter(stream.readline, ""):
            into.append(line.rstrip("\n"))
            if stdout and line.startswith("tensorquill-server http on ") and not found:
                found.append(line.split()[-1])
                started.set()
        started.set()

    for stream, into, stdout in ((process.stdout, out, True), (process.stderr, err, False)):
        threading.Thread(target=keep, args=(stream, into, stdout), daemon=True).start()

    def said() -> str:
        return "\n".join(["stdout:", *out, "stderr:", *err])

    try:
        if not started.wait(60) or not found:
            code = process.poll()
            ended = f"ended with exit status {code}" if code is not None else "is still running"
            raise Failed(f"serve gave no read API start line ({ended})\n{said()}")
        address = found[0]
        deadline = time.monotonic() + 120
        status = report = None
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise Failed(f"serve ended with exit status {process.returncode} before the rank was judged\n{said()}")
            try:
                code, status = get(address, "/v1/status")
                if code == 200 and status.get("judge_intake") is True:
                    code, report = get(address, f"/v1/runs/{RUN}/ranks/0/report")
                    if code == 200 and report.get("last_step") == last:
                        break
            except (OSError, ValueError, http.client.HTTPException):
                pass
            time.sleep(0.2)
        else:
            raise Failed(f"serve: no report through step {last} within 120 s (status {status}, report "
                         f"{None if report is None else report.get('last_step')})\n{said()}")
        if status.get("protocol") != protocol:
            raise Failed(f"serve: /v1/status gives protocol {status.get('protocol')}, the SDK's is {protocol}")
        process.send_signal(signal.SIGTERM)
        try:
            code = process.wait(60)
        except subprocess.TimeoutExpired:
            raise Failed(f"serve did not end within 60 s of SIGTERM\n{said()}") from None
        if code != 0:
            raise Failed(f"serve ended with exit status {code} after SIGTERM\n{said()}")
        return f"read API on {address}: protocol {status['protocol']}, rank 0 judged through step {last}"
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(10)


def mcp(script: Path, env: dict, proj: Path, records: Path) -> str:
    """Step 7: initialize and tools/list over standard input and output."""
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                    "clientInfo": {"name": "installed-pair", "version": "0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    out = run([script, records], env, proj, "tensorquill-mcp", timeout=120,
              stdin="".join(json.dumps(message) + "\n" for message in messages))
    replies = {reply.get("id"): reply for reply in map(json.loads, out.splitlines())}
    server = replies.get(1, {}).get("result", {}).get("serverInfo", {})
    tools = [tool["name"] for tool in replies.get(2, {}).get("result", {}).get("tools", [])]
    if not server or "get_series" not in tools or "list_runs" not in tools:
        raise Failed(f"tensorquill-mcp: initialize gave {server}, tools/list gave {tools}\n{out}")
    return f"MCP server {server.get('name')} lists {len(tools)} tools: {', '.join(tools)}"


def check(args: argparse.Namespace, work: Path) -> None:
    server_wheel, sdk_wheel = Path(args.server_wheel).resolve(), Path(args.sdk_wheel).resolve()
    if not sdk_wheel.is_file() or not (server_wheel.is_file() or server_wheel.is_dir()):
        raise Failed(f"{sdk_wheel} is not a file, or {server_wheel} is neither a file nor a folder")
    if CHECKOUT is not None and inside(work, CHECKOUT):
        raise Failed(f"the work folder {work} is inside the checkout {CHECKOUT}")
    env = clean_env(work)
    subprocess.run([args.python, "-m", "venv", str(work / "venv")], check=True, env=env)
    scripts = work / "venv" / ("Scripts" if os.name == "nt" else "bin")
    python = scripts / ("python.exe" if os.name == "nt" else "python")
    pip = [python, "-m", "pip", "install", "--quiet", "--only-binary", ":all:"]
    if args.torch_index_url:
        run([*pip, "torch", "--index-url", args.torch_index_url], env, work, "pip install torch")
    if server_wheel.is_dir():
        # A folder of server wheels is offered to pip as an index offers them, the platform's own and the fallback
        # side by side: pip must choose, and the fallback has no program, so step 1 fails if pip took it. No index
        # for this one, so that a tensorquill-server on PyPI cannot stand in for the wheels given; the SDK's range
        # is then resolved against the one installed.
        run([*pip, "--no-index", "--find-links", server_wheel, "tensorquill-server"], env, work,
            "pip install of tensorquill-server from the folder")
        run([*pip, "--find-links", server_wheel, f"{sdk_wheel}[{EXTRAS}]"], env, work, "pip install of the SDK wheel")
    else:
        run([*pip, server_wheel, f"{sdk_wheel}[{EXTRAS}]"], env, work, "pip install of the two wheels")
    say(f"installed {server_wheel.name} and {sdk_wheel.name}[{EXTRAS}] into {work / 'venv'}")

    proj = work / "proj"
    proj.mkdir()
    where = json.loads(run([python, "-c", WHERE], env, proj, "import tensorquill"))
    if not inside(Path(where["file"]), work / "venv"):
        raise Failed(f"tensorquill was imported from {where['file']}, not from the virtual environment")
    binary = scripts / ("tensorquill-server.exe" if os.name == "nt" else "tensorquill-server")
    if where["binary"] is None or Path(where["binary"]).resolve() != binary.resolve():
        raise Failed(f"judge.find_binary() gives {where['binary']}, not the installed {binary}")
    say(f"1. tensorquill from {where['file']}; tensorquill-server's wheel tags {', '.join(where['server'])}; the binary"
        f" serve starts is {where['binary']}; versions {where['versions']}")

    run([python, "-m", "tensorquill", "--help"], env, proj, "python -m tensorquill --help")
    say("2. python -m tensorquill --help")

    (proj / "capture.py").write_text(CAPTURE, encoding="utf-8")
    run([python, "capture.py"], env, proj, "the capture")
    records = proj / "tensorquill-out" / f"{RUN}.rank0.jsonl"
    lines = [json.loads(line) for line in records.read_text(encoding="utf-8").splitlines() if line.strip()]
    steps = [line["step"] for line in lines if "step" in line and line.get("record") != "scalars"]
    if steps != list(range(STEPS)):
        raise Failed(f"the capture wrote steps {steps[:5]}...{steps[-5:]}, not 0 to {STEPS - 1}")
    say(f"3. {STEPS}-step capture on the CPU -> {records}")

    run([python, "-m", "tensorquill", records], env, proj, "python -m tensorquill <records>")
    evidence = records.with_name(f"{RUN}.rank0.evidence.json")
    if not evidence.is_file() or json.loads(evidence.read_text(encoding="utf-8")).get("run_id") != RUN:
        raise Failed(f"python -m tensorquill wrote no evidence for {RUN} at {evidence}")
    say(f"4. python -m tensorquill {records.name} -> {evidence.name}")

    spoken = run([binary, "protocol"], env, proj, "tensorquill-server protocol").strip()
    if spoken != str(where["protocol"]):
        raise Failed(f"the installed tensorquill-server speaks protocol {spoken} and the installed tensorquill needs "
                     f"protocol {where['protocol']}")
    say(f"5. both speak protocol {spoken}")

    say(f"6. {serve_and_read(python, env, proj, records.parent, where['protocol'], steps[-1])}; serve stopped, exit 0")
    say(f"7. {mcp(scripts / 'tensorquill-mcp', env, proj, records)}")


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--server-wheel", required=True)
    parser.add_argument("--sdk-wheel", required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--torch-index-url")
    parser.add_argument("--work")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)
    work = Path(args.work).resolve() if args.work else Path(tempfile.mkdtemp(prefix="tensorquill-pair-"))
    work.mkdir(parents=True, exist_ok=True)
    say(f"work folder {work}")
    try:
        check(args, work)
    except (Failed, subprocess.SubprocessError, OSError, ValueError) as error:
        say(f"FAILED: {error}")
        return 1
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
    say("PASSED: the installed tensorquill and tensorquill-server work together")
    return 0


if __name__ == "__main__":
    sys.exit(main())
