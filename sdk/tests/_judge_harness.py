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


PROC = Path("/proc")
HAS_PROC = (PROC / "self" / "stat").is_file()


def processes() -> list[tuple[int, int, str, str]]:
    """Every process as (pid, parent pid, state, command line). Read from /proc where there is one (Linux), and
    from `ps` elsewhere (macOS), with one `-o` for each column and an unlimited width: procps reads `-o a=,b=` as
    one column named "a,b=" or as two, by its personality, and cuts a command line to the terminal's width, or to
    `COLUMNS`, when it chooses to."""
    if HAS_PROC:
        return read_proc(PROC)
    listed = subprocess.run(["ps", "-A", "-ww", "-o", "pid=", "-o", "ppid=", "-o", "stat=", "-o", "command="],
                            capture_output=True, text=True, check=True,
                            env={key: value for key, value in os.environ.items() if key != "COLUMNS"}).stdout
    found = []
    for line in listed.splitlines():
        parts = line.split(None, 3)
        if len(parts) >= 3:
            found.append((int(parts[0]), int(parts[1]), parts[2], parts[3] if len(parts) == 4 else ""))
    return found


def read_proc(root: Path) -> list[tuple[int, int, str, str]]:
    """`processes` from a /proc folder: each numbered folder's `stat` and `cmdline`."""
    found = []
    for entry in root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            # pid (comm) state ppid ...: comm may hold spaces and parentheses, so split after the last ")".
            fields = stat[stat.rindex(")") + 2:].split()
            found.append((int(entry.name), int(fields[1]), fields[0], command))
        except (OSError, ValueError, IndexError):  # ended while listed, or a stat this does not read
            continue
    return found


def children(pid: int) -> list[int]:
    """The processes whose parent is `pid`."""
    return [child for child, parent, _, _ in processes() if parent == pid]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A zombie is not running.
    return any(found == pid and not state.startswith("Z") for found, _, state, _ in processes())


def servers_under(pid: int) -> list[int]:
    """The tensorquill-server processes whose parent is `pid` (a serve command's server)."""
    return [child for child, parent, _, command in processes() if parent == pid and "tensorquill-server" in command]


# `python -m tensorquill` with faulthandler registered on SIGUSR1 first: the same module run as __main__ with the
# same sys.argv (runpy sets argv[0] as -m does), and a stack dump on request. A test that gives up on a serve asks
# for the dump with SIGUSR1 and then ends it with SIGKILL: no SIGABRT, which on macOS writes a crash report and puts
# a "Python quit unexpectedly" window on the screen for each serve so ended.
SERVE = [sys.executable, "-c", "import faulthandler, runpy, signal; faulthandler.register(signal.SIGUSR1, "
         "all_threads=True); runpy.run_module('tensorquill', run_name='__main__', alter_sys=True)"]
DUMP_STACKS = "import faulthandler, signal; faulthandler.register(signal.SIGUSR1, all_threads=True)"


def stack_dump(process: subprocess.Popen) -> None:
    """Asks `process` (a serve that did not stop, started with faulthandler on SIGUSR1: `SERVE`, `DUMP_STACKS`)
    for each thread's stack on its stderr, gives it a second to write them, and ends it with SIGKILL; its server,
    started with --exit-with-parent, follows. The stderr reader is given a moment to take the dump."""
    if process.poll() is None:
        process.send_signal(signal.SIGUSR1)
        time.sleep(1.0)
        process.kill()
    process.wait(10)
    time.sleep(0.5)


def process_table(pid: int) -> str:
    """For an assertion's message: how the processes were read, `pid`'s children and every process whose command
    line holds tensorquill-server, each as pid, parent, state and command."""
    table = processes()
    shown = [row for row in table if row[1] == pid or "tensorquill-server" in row[3]]
    return "\n".join([f"processes read from {'/proc' if HAS_PROC else 'ps'} ({len(table)} listed); serve is {pid}:",
                      *(f"  {child} {parent} {state} {command}" for child, parent, state, command in shown)])


class Served:
    """One `python -m tensorquill serve --records <folder> --store <store>`, its lines kept, its server's address
    and pid read from its start."""

    def __init__(self, base: Path, records: Path, store: Path, *extra: str, interval: float = 0.3,
                 env: dict[str, str] | None = None, wait: bool = True) -> None:
        self.base, self.records, self.store = base, records, store
        self.reads = base / f"reads-{time.monotonic_ns()}.jsonl"
        command = [*SERVE, "serve", "--records", str(records), "--store", str(store),
                   "--flush-seconds", "0.2", "--watchdog-seconds", "0.3", "--http-listen", "127.0.0.1:0",
                   "--judge-interval", str(interval), *extra]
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
        """Keeps `stream`'s lines in `into` until the command ends, then closes it (as `JudgedServer._keep`)."""
        try:
            for line in iter(stream.readline, ""):
                into.append(line.rstrip("\n"))
                if stdout and line.startswith("tensorquill-server http on "):
                    self.address = line.split()[-1]
                    self._started.set()
        except (OSError, ValueError):  # closed under the reader
            pass
        finally:
            stream.close()
            self._started.set()

    def said(self) -> str:
        return "\n".join(["stdout:", *self.out, "stderr:", *self.err])

    @property
    def server_pid(self) -> int:
        found = servers_under(self.process.pid)
        assert len(found) == 1, f"{found}\n{process_table(self.process.pid)}\n{self.said()}"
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
        try:
            code = self.process.wait(timeout)
        except subprocess.TimeoutExpired:
            table = process_table(self.process.pid)
            stack_dump(self.process)
            raise AssertionError(f"serve did not end within {timeout:g} s of signal {sig}\n{table}\n{self.said()}") \
                from None
        time.sleep(0.1)
        return code

    def kill(self) -> None:
        """Every process of it, at once: the command and its server (found first, so that a lookup that finds no
        server fails here instead of leaving the server to stop by --exit-with-parent)."""
        pids = [self.process.pid, self.server_pid, *children(self.process.pid)]
        for pid in dict.fromkeys(pids):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.process.wait(30)


def bearer(endpoint: str) -> list[tuple[bytes, bytes]]:
    """The headers a test's own Flight client presents to `endpoint`: the senders' token a `serve` keeps for its
    port (`flight.served_token`, as the SDK's senders read it; `serve` makes one since Dec 4, 2026), or none for a
    server started without `serve`."""
    from tensorquill.flight import served_token

    token = served_token(endpoint)
    return [(b"authorization", f"Bearer {token}".encode())] if token else []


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
        command = [*SERVE, "serve", "--listen", f"127.0.0.1:{port}", "--store", str(store),
                   "--judge-interval", str(interval), *extra]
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
                self.process.stdout.close()
                raise AssertionError("serve ended before its server listened:\n" + "\n".join(self.err))
            self.out.append(line.rstrip("\n"))
            if line.startswith("tensorquill-server listening on "):
                break
        self.port = int(line.rsplit(":", 1)[1])
        self.endpoint = f"grpc://127.0.0.1:{self.port}"
        threading.Thread(target=self._keep, args=(self.process.stdout, self.out), daemon=True).start()

    @staticmethod
    def _keep(stream: Any, into: list[str]) -> None:
        """Keeps `stream`'s lines in `into` until the command ends, then closes it: a pipe left to the collector is
        a ResourceWarning, and one whose JudgedServer is still referenced at exit is printed after pytest's last line
        ("sys:1: ResourceWarning: unclosed file", seen on a Linux runner on Dec 4, 2026)."""
        try:
            for line in iter(stream.readline, ""):
                into.append(line.rstrip("\n"))
        except (OSError, ValueError):  # closed under the reader
            pass
        finally:
            stream.close()

    @property
    def server_pid(self) -> int | None:
        found = servers_under(self.process.pid)
        return found[0] if found else None

    def terminate(self) -> int:
        """SIGTERM to the command, which stops its server with SIGTERM (the server writes what it has buffered) and
        exits with the server's status."""
        self.process.send_signal(signal.SIGTERM)
        try:
            status = self.process.wait(60)
            if status != 0:
                # Seen once on a GitHub-hosted Linux runner on Dec 3, 2026: status -6 (SIGABRT) with nothing said of
                # why. What the command and its server wrote goes to stderr, which pytest shows beside the failure.
                print(f"serve ended with status {status}", "stdout:", *self.out, "stderr:", *self.err,
                      sep="\n", file=sys.stderr)
            return status
        except subprocess.TimeoutExpired:
            table = process_table(self.process.pid)
            stack_dump(self.process)
            raise AssertionError("serve did not end within 60 s of a SIGTERM\n" + table + "\n" +
                                 "\n".join(["stdout:", *self.out, "stderr:", *self.err])) from None

    def kill(self) -> None:
        """SIGKILL of the server, then of the command: whatever was only in the server's memory is gone, and the
        server writes no stop mark (its last status still says it runs). While the command runs its server must be
        found: a SIGKILL of the command alone would let the server stop cleanly (--exit-with-parent) and write the
        mark, which is another case than the one a kill stands for."""
        server = self.server_pid
        assert server is not None or self.process.poll() is not None, \
            f"no server found under serve to kill\n{process_table(self.process.pid)}"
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
