"""`python -m tensorquill serve` run by a test: the server binary as its child and the judge in its own process,
over a records folder (the folder route), as the judge's tests (`test_judge_worker.py`, `test_serve_command.py`)
drive it. Not a test module."""

from __future__ import annotations

import http.client
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from tensorquill import evidence as ev
from tensorquill.judge import find_binary

SDK = Path(__file__).resolve().parents[1]
BINARY = find_binary()
HAS_BINARY = bool(BINARY) and os.path.isfile(BINARY)
# Given to every server a test starts through `serve`. A server with no detectors of its own takes the flag as one
# that changes nothing; a server that still has them (before the Rust detectors left the server) needs it before it
# takes a judge's reports: its intake refuses a token without it. So the tests run against either.
NO_DETECT = ("--no-detect",)
try:  # each test is collected and skipped without pyarrow
    import pyarrow  # noqa: F401
    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False


def serve_env(base: Path, **extra: str) -> dict[str, str]:
    """The environment of a `serve` command: none of the caller's TensorQuill settings, the package of this tree
    first on the path, the binary named, and the server's state and cache folders under `base`."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("TENSORQUILL")}
    env["PYTHONPATH"] = os.pathsep.join([str(SDK / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    if BINARY:
        env["TENSORQUILL_SERVER_BIN"] = str(BINARY)
    env["XDG_STATE_HOME"] = str(base / "state")
    env["XDG_CACHE_HOME"] = str(base / "cache")
    env.update(extra)
    return env


def children(pid: int) -> list[int]:
    """The processes whose parent is `pid`."""
    listed = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True, check=True).stdout
    return [int(child) for child, parent in (line.split() for line in listed.splitlines() if line.strip())
            if int(parent) == pid]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A zombie is not running: ask ps for its state.
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith("Z")


class Served:
    """One `python -m tensorquill serve --records <folder> --store <store>`, its lines kept, its server's address
    and pid read from its start."""

    def __init__(self, base: Path, records: Path, store: Path, *extra: str, interval: float = 0.3,
                 env: dict[str, str] | None = None, wait: bool = True) -> None:
        self.base, self.records, self.store = base, records, store
        self.reads = base / f"reads-{time.monotonic_ns()}.jsonl"
        command = [sys.executable, "-m", "tensorquill", "serve", "--records", str(records), "--store", str(store),
                   "--flush-seconds", "0.2", "--watchdog-seconds", "0.3", "--http-listen", "127.0.0.1:0",
                   "--judge-interval", str(interval), *NO_DETECT, *extra]
        if "--no-detect" in extra:
            command.remove("--no-detect")  # once: the server refuses a flag given twice
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                        env=serve_env(base, TENSORQUILL_JUDGE_READS=str(self.reads), **(env or {})),
                                        cwd=SDK)
        self.out: list[str] = []
        self.err: list[str] = []
        self.address: str | None = None
        self._started = threading.Event()
        threading.Thread(target=self._read, args=(self.process.stdout, self.out, True), daemon=True).start()
        threading.Thread(target=self._read, args=(self.process.stderr, self.err, False), daemon=True).start()
        if wait:
            assert self._started.wait(60), self.said()
            assert self.address is not None, self.said()
            self.wait_for(lambda: self.intake_on(), "the judge intake to come on")

    def _read(self, stream: Any, into: list[str], stdout: bool) -> None:
        for line in iter(stream.readline, ""):
            into.append(line.rstrip("\n"))
            if stdout and line.startswith("tensorquill-server http on "):
                self.address = line.split()[-1]
                self._started.set()
        self._started.set()

    def said(self) -> str:
        return "\n".join(["stdout:", *self.out, "stderr:", *self.err])

    @property
    def server_pid(self) -> int:
        found = [pid for pid in children(self.process.pid) if "tensorquill-server" in _command(pid)]
        assert len(found) == 1, (found, self.said())
        return found[0]

    def get(self, path: str) -> tuple[int, Any]:
        host, port = self.address.rsplit(":", 1)
        connection = http.client.HTTPConnection(host, int(port), timeout=30)
        try:
            connection.putrequest("GET", path, skip_host=True, skip_accept_encoding=True)
            connection.putheader("Host", self.address)
            connection.endheaders()
            response = connection.getresponse()
            body = response.read()
        finally:
            connection.close()
        return response.status, (json.loads(body) if body else None)

    def intake_on(self) -> bool:
        try:
            status, body = self.get("/v1/status")
        except OSError:
            return False
        return status == 200 and body.get("judge_intake") is True

    def wait_for(self, done, what: str, timeout: float = 90.0, said=None) -> None:
        deadline = time.monotonic() + timeout
        while not done():
            assert self.process.poll() is None, f"serve ended ({self.process.returncode}) waiting for {what}\n{self.said()}"
            assert time.monotonic() < deadline, \
                f"no {what} within {timeout:g} s{f' ({said()})' if said else ''}\n{self.said()}"
            time.sleep(0.1)

    def part_reads(self) -> list[dict]:
        if not self.reads.exists():
            return []
        return [json.loads(line) for line in self.reads.read_text(encoding="utf-8").splitlines() if line.strip()]

    def stop(self, sig: int = signal.SIGTERM, timeout: float = 60.0) -> int:
        if self.process.poll() is None:
            self.process.send_signal(sig)
        code = self.process.wait(timeout)
        time.sleep(0.1)
        return code

    def kill(self) -> None:
        """Every process of it, at once: the command and its server."""
        pids = [self.process.pid, *children(self.process.pid)]
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.process.wait(30)


def _command(pid: int) -> str:
    return subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout


def judged(store: Path, run: str, ranks: dict[int, int]) -> bool:
    """Whether each of `ranks` (rank: its last step) has a current report through that step."""
    for rank, last in ranks.items():
        look = ev.read_server_report(store / "runs" / run / f"rank={rank}")
        if look["state"] != "current" or look["report"].get("last_step") != last:
            return False
    return True


def stored_rows(store: Path, run: str, rank: int) -> list[tuple[int, int]]:
    """Every stored row's attempt and step, of every part of the rank."""
    folder = store / "runs" / run / f"rank={rank}"
    return [(r.get("attempt", 0), int(r["step"])) for part in ev._parquet_parts(folder, rank) for r in ev._read_part(part)]


class JudgedServer:
    """A server with the judge beside it, as a test of the store's readers wants one: `python -m tensorquill serve
    --listen 127.0.0.1:0 --store <store> --http-listen 127.0.0.1:0 <extra>`, with the interface of
    `test_flight_e2e.Server` (`process`, `port`, `endpoint`, `terminate`, `kill`). Every rank's
    `incidents.json` and the run's cross-rank object come from the judge, judged every `interval` seconds. A
    `--thresholds` among `extra` is the judge's. `process` is the command; its server is its child."""

    def __init__(self, store: Path, port: int = 0, *extra: str, interval: float = 0.1,
                 env: dict[str, str] | None = None) -> None:
        base = Path(store).parent
        command = [sys.executable, "-m", "tensorquill", "serve", "--listen", f"127.0.0.1:{port}", "--store", str(store),
                   "--judge-interval", str(interval), *NO_DETECT, *extra]
        if "--no-detect" in extra:
            command.remove("--no-detect")  # once: the server refuses a flag given twice
        if not any(arg == "--http-listen" or arg.startswith("--http-listen=") for arg in extra):
            command += ["--http-listen", "127.0.0.1:0"]  # never serve's fixed default: tests run side by side
        full = serve_env(base, **(env or {}))
        # The caller's own state and cache folders (conftest sets them for the session), not ones under the store.
        for name in ("XDG_STATE_HOME", "XDG_CACHE_HOME"):
            if os.environ.get(name):
                full[name] = os.environ[name]
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=full,
                                        cwd=SDK)
        self.err: list[str] = []
        self.out: list[str] = []
        threading.Thread(target=self._keep, args=(self.process.stderr, self.err), daemon=True).start()
        while True:
            line = self.process.stdout.readline()
            if not line:
                self.process.wait(30)
                raise AssertionError("serve ended before its server listened:\n" + "\n".join(self.err))
            self.out.append(line.rstrip("\n"))
            if line.startswith("tensorquill-server listening on "):
                break
        self.port = int(line.rsplit(":", 1)[1])
        self.endpoint = f"grpc://127.0.0.1:{self.port}"
        threading.Thread(target=self._keep, args=(self.process.stdout, self.out), daemon=True).start()

    @staticmethod
    def _keep(stream: Any, into: list[str]) -> None:
        try:
            for line in iter(stream.readline, ""):
                into.append(line.rstrip("\n"))
        except (OSError, ValueError):  # closed under the reader
            pass

    @property
    def server_pid(self) -> int | None:
        found = [pid for pid in children(self.process.pid) if "tensorquill-server" in _command(pid)]
        return found[0] if found else None

    def terminate(self) -> int:
        """SIGTERM to the command, which stops its server with SIGTERM (the server writes what it has buffered) and
        exits with the server's status."""
        self.process.send_signal(signal.SIGTERM)
        code = self.process.wait(60)
        return code

    def kill(self) -> None:
        """SIGKILL of the server, then of the command: whatever was only in the server's memory is gone."""
        server = self.server_pid
        if server is not None:
            try:
                os.kill(server, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            self.process.kill()
        except ProcessLookupError:
            pass
        self.process.wait(30)
        if server is not None:
            deadline = time.monotonic() + 10
            while alive(server) and time.monotonic() < deadline:
                time.sleep(0.05)


def start_server(store: Path, *extra: str, interval: float = 0.1):
    """The server a store's tests start: with the judge beside it (`JudgedServer`), or, when `extra` holds
    `--no-detect`, the binary alone (`test_flight_e2e.Server`), which judges nothing and writes no report: what a
    server started with `--no-detect` was before the Rust detectors were retired."""
    if "--no-detect" in extra:
        from test_flight_e2e import Server

        return Server(store, 0, *extra)
    return JudgedServer(store, 0, *extra, interval=interval)
