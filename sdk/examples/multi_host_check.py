"""Training ranks on several hosts, one server and its judge on another: does the design hold across hosts?

Every multi-rank check elsewhere in this repository runs processes on one machine, with one host name,
one clock, one disk and loopback between them. Here each host is a Docker container with its own host
name, address, disk (a volume) and network stack on a private Docker network. The server and its judge
(`python -m tensorquill serve`) run in a container of their own; the training ranks are small CPU jobs
that stream with `tensorquill.init(..., endpoint=...)`. Each row seeds one condition and checks the
report it should give. The script prints one line a row and exits 1 when a row that checks something
fails (rows marked MEASURED only measure).

    python sdk/examples/multi_host_check.py                 # build the image, run every row once
    python sdk/examples/multi_host_check.py --rows 1,3 --runs 3 --report out.json
    python sdk/examples/multi_host_check.py --list          # the rows, without Docker

It needs Docker with Linux containers (checked with Colima on an Apple M1 Pro, a VM of 6 CPUs and 8 GB,
Dec 1, 2026, local time), and the repository on a path the Docker daemon can mount (the server is built in a
`rust` container from `server/`). The host side uses the standard library only; the image holds
Python 3.10, PyTorch 2.6 (CPU), pyarrow 17, the SDK from this checkout and a release build of the
server without the S3 and GCS features. Nothing is pushed anywhere. Every container, network and
volume it makes carries the label `tensorquill-multi-host` and is removed at the end (`--keep` leaves
them); the image and the build volumes stay unless `--remove-build-cache`.

What it cannot show: NCCL collectives and anything of a GPU; capture overhead; real separate kernels
and clocks (containers share the VM's kernel and its one real clock, so a clock is moved with
libfaketime, which moves what the process reads, not the kernel's).

The same file runs inside the containers: `_rank-host` (a host's training ranks, forked from one
interpreter that imported torch, so that many ranks fit in the VM's memory), `_check` (the store
against the hosts' own files, and the reports against `build_evidence`), and `_procs`, `_reports`,
`_done` (small readers for the measurements).
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

LABEL = "tensorquill-multi-host"
PREFIX = "tqmh"
IMAGE = "tensorquill-multi-host:dev"
RUST_IMAGE = "rust:1.100-slim-bookworm"
NETWORK = f"{PREFIX}-net"
SUBNET = "10.231.7"  # the private network's /24; the server is .10, host-a .11, host-b .12, ...
SERVER = f"{PREFIX}-judge"
SERVER_HOST = "judge-host"
FLIGHT_PORT = 50051
STORE_VOLUME = f"{PREFIX}-store"
BUILD_VOLUMES = (f"{PREFIX}-cargo-registry", f"{PREFIX}-target")
SCRIPT_IN_IMAGE = "/opt/tensorquill/multi_host_check.py"
HOSTS = ("host-a", "host-b", "host-c", "host-d", "host-e")

# The server's flags in every row: short enough that a row takes a minute or two. A rank whose steps
# stop for 6 s is silent, critical at 20 s; a phase other than training with no sign of work is
# suspected after 10 s. A sender's connection that has sent nothing for 2 s is pinged, and closed when the
# ping is not answered within 5 s (the defaults are 30 s and 20 s): a host cut off is found gone within 7 s,
# with room in the 5 s for TCP to resend a lost answer under row 2's netem loss.
SERVER_FLAGS = ("--watchdog-seconds", "1", "--flush-seconds", "0.5", "--silent-seconds", "6", "--silent-factor", "0",
                "--critical-seconds", "20", "--start-seconds", "60", "--pause-seconds", "10", "--judge-interval", "1",
                "--keepalive-seconds", "2", "--keepalive-timeout-seconds", "5")
KEEPALIVE_SECONDS = 2.0 + 5.0  # a connection whose sender vanished is closed within this long
HEARTBEAT_SECONDS = 1.0

# The rows: (id, name, what is seeded and what the report should say). Printed by --list; a test reads it.
ROWS = (
    ("1", "streams", "4 ranks on 2 hosts stream to one server: one run, every rank, the store's rows equal to "
                     "each host's file by attempt and step (none lost, none doubled)"),
    ("2", "netem", "row 1 under tc netem on both rank hosts: 100 ms +- 20 ms delay and 5% packet loss, with an 8 s "
                   "pause that sends nothing on every rank: the server's keepalive pings are answered, no stream "
                   "dropped"),
    ("3", "cut", "one host's network disconnected for 50 s and connected again: while cut its ranks read stopped, "
                 "then reconnecting and lost once the server's keepalive closes their connections, the run "
                 "rank_silent with lost_connection; active after, the run finished, nothing lost or doubled"),
    ("4", "kill", "a Gloo job over 2 hosts, one host killed (docker kill): its ranks lost and named, the others' "
                  "verdict by the rule, their captures whole"),
    ("4b", "cut-then-kill", "the same, the host first cut off and then killed, as a host that loses power: no "
                            "connection is closed, the server's keepalive finds them gone and its ranks are lost"),
    ("5", "server-restart", "the server's container restarted twice mid-run (SIGTERM, then SIGKILL and start), "
                            "store on a volume: nothing lost or doubled, the ranks and reports come back"),
    ("6", "clocks", "hosts 2 h ahead and 90 min behind (libfaketime): liveness and the pause limit as on a true "
                    "clock, a resume on a host whose clock is behind (a lower attempt number) is the newest "
                    "attempt, and what a reader with another clock reads"),
    ("7", "judge-elsewhere", "every rank's report and the all-ranks view, made on the server's host, equal "
                             "build_evidence and the Python cross-rank functions on the hosts' own files"),
    ("8", "replica-and-duplicates", "a Gloo DDP job over 2 hosts with a planted weight on one rank and one "
                                    "batch drawn by two ranks on different hosts: both reported, the right ranks "
                                    "named"),
    ("9", "scale", "32 and 64 ranks over 4 hosts: the server's and the judge's CPU and memory and how late a "
                   "report is (a measurement)"),
)
ROW_IDS = tuple(row[0] for row in ROWS)


# ----------------------------------------------------------------------------------------------------
# The host side: Docker only, standard library only.
# ----------------------------------------------------------------------------------------------------

def docker(*args: str, timeout: float = 600, check: bool = True, quiet: bool = False) -> subprocess.CompletedProcess:
    result = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    if check and result.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args[:3])} ... exited {result.returncode}: "
                           f"{(result.stderr or result.stdout).strip()[-800:]}")
    return result


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def remove_everything(build_cache: bool = False) -> None:
    """Every container, network and volume this script made (by label), the build volumes too when asked."""
    found = docker("ps", "-aq", "--filter", f"label={LABEL}", check=False).stdout.split()
    if found:
        docker("rm", "-f", *found, check=False)
    for network in docker("network", "ls", "-q", "--filter", f"label={LABEL}", check=False).stdout.split():
        docker("network", "rm", network, check=False)
    for volume in docker("volume", "ls", "-q", "--filter", f"label={LABEL}", check=False).stdout.split():
        if build_cache or volume not in BUILD_VOLUMES:
            docker("volume", "rm", "-f", volume, check=False)


def build(image: str) -> None:
    """The server built for Linux in a rust container (its registry and target folder on volumes, so a
    rebuild is incremental), then the image from a staging folder holding the SDK, this script and that
    binary."""
    root = repository_root()
    for volume in BUILD_VOLUMES:
        docker("volume", "create", "--label", LABEL, volume)
    print(f"building tensorquill-server for Linux in {RUST_IMAGE} ...", flush=True)
    docker("run", "--rm", "--label", LABEL, "-v", f"{BUILD_VOLUMES[0]}:/usr/local/cargo/registry",
           "-v", f"{BUILD_VOLUMES[1]}:/target", "-v", f"{root / 'server'}:/src/server:ro", "-w", "/src/server",
           "-e", "CARGO_TARGET_DIR=/target", RUST_IMAGE,
           "cargo", "build", "--release", "--locked", "--no-default-features", timeout=3600)
    stage = Path(tempfile.mkdtemp(prefix="tqmh-image-"))
    try:
        holder = f"{PREFIX}-copy-{secrets.token_hex(3)}"
        docker("create", "--name", holder, "--label", LABEL, "-v", f"{BUILD_VOLUMES[1]}:/target", "alpine", "true")
        try:
            docker("cp", f"{holder}:/target/release/tensorquill-server", str(stage / "tensorquill-server"))
        finally:
            docker("rm", "-f", holder, check=False)
        sdk = root / "sdk"
        shutil.copytree(sdk / "src", stage / "sdk" / "src",
                        ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
        for name in ("pyproject.toml", "hatch_build.py", "README.md", "LICENSE-APACHE", "LICENSE-MIT"):
            shutil.copy2(sdk / name, stage / "sdk" / name)
        (stage / "server").mkdir()
        shutil.copy2(root / "server" / "Cargo.toml", stage / "server" / "Cargo.toml")  # the package's version
        shutil.copy2(Path(__file__).resolve(), stage / "multi_host_check.py")
        shutil.copy2(Path(__file__).resolve().parent / "multi_host" / "Dockerfile", stage / "Dockerfile")
        print(f"building the image {image} ...", flush=True)
        docker("build", "-q", "-t", image, str(stage), timeout=3600)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def is_stopped(entry: dict) -> bool:
    """The server's rule for a stopped rank (watchdog::is_stopped, evidence.rank_is_stopped)."""
    state = entry.get("state")
    return state in ("silent", "lost", "unresponsive") or (
        state == "reconnecting" and entry.get("severity") in ("warning", "critical"))


class Cluster:
    """One row's hosts: the network, the server's container and the rank hosts' containers, with fresh
    volumes. Every name is fixed, so a run left behind is found and removed by the next."""

    def __init__(self, image: str, row: str) -> None:
        self.image, self.row = image, row
        self.token = secrets.token_hex(16)
        self.run = f"mh{row}-{secrets.token_hex(4)}"
        self.hosts: dict[str, str] = {}  # host name -> its address
        self.started = time.time()

    # -- making it ------------------------------------------------------------------------------
    def up(self) -> None:
        remove_everything()
        docker("network", "create", "--label", LABEL, "--subnet", f"{SUBNET}.0/24", NETWORK)
        docker("volume", "create", "--label", LABEL, STORE_VOLUME)

    def start_server(self) -> None:
        docker("run", "-d", "--name", SERVER, "--hostname", SERVER_HOST, "--label", LABEL,
               "--network", NETWORK, "--ip", f"{SUBNET}.10", "--network-alias", SERVER_HOST,
               "-v", f"{STORE_VOLUME}:/store", "-e", f"TENSORQUILL_TOKEN={self.token}", self.image,
               "python", "-m", "tensorquill", "serve", "--listen", f"0.0.0.0:{FLIGHT_PORT}", "--store", "/store",
               *SERVER_FLAGS)
        self.wait_for(lambda: "listening on" in self.server_log(), 60, "the server's listening line")

    def server_log(self) -> str:
        result = docker("logs", SERVER, check=False)
        return result.stdout + result.stderr

    def start_host(self, host: str, spec: dict, *, netem: str | None = None, faketime: str | None = None) -> None:
        address = f"{SUBNET}.{11 + HOSTS.index(host)}"
        self.hosts[host] = address
        volume = f"{PREFIX}-out-{host}"
        docker("volume", "create", "--label", LABEL, volume)
        spec = {"run": self.run, "endpoint": f"grpc://{SERVER_HOST}:{FLIGHT_PORT}", "heartbeat": HEARTBEAT_SECONDS,
                "every": 5, "lr": 0.01, "step_seconds": 0.05, "host": host, **spec}
        command = f"exec python {SCRIPT_IN_IMAGE} _rank-host " + _shell_quote(json.dumps(spec))
        if faketime:
            # Only the processes of this container read the moved clock; the monotonic clock is left alone,
            # so waits and deadlines are not disturbed (libfaketime fakes it too unless told not to).
            command = "export LD_PRELOAD=$(ls /usr/lib/*/faketime/libfaketimeMT.so.1); " + command
        if netem:
            command = f"tc qdisc add dev eth0 root netem {netem} && " + command
        extra = ["--cap-add", "NET_ADMIN"] if netem else []
        if faketime:
            extra += ["-e", f"FAKETIME={faketime}", "-e", "DONT_FAKE_MONOTONIC=1"]
        docker("run", "-d", "--name", f"{PREFIX}-{host}", "--hostname", host, "--label", LABEL,
               "--network", NETWORK, "--ip", address, "--network-alias", host, "-v", f"{volume}:/out", "-w", "/out",
               "-e", f"TENSORQUILL_TOKEN={self.token}", "-e", "GLOO_SOCKET_IFNAME=eth0", *extra, self.image,
               "sh", "-c", command)

    # -- looking at it --------------------------------------------------------------------------
    def status(self) -> dict | None:
        result = docker("exec", SERVER, "cat", f"/store/runs/{self.run}/watchdog.json", check=False, timeout=30)
        if result.returncode != 0:
            return None
        try:
            return json.loads(result.stdout)
        except ValueError:
            return None

    def read_status(self) -> dict:
        """The run's status, or an error: for a check, a status that cannot be read is a failure."""
        status = self.status()
        if status is None:
            raise RuntimeError(f"the status of {self.run} cannot be read")
        return status

    def states(self, status: dict | None = None) -> dict[int, dict]:
        status = self.status() if status is None else status
        return {entry["rank"]: entry for entry in (status or {}).get("ranks") or [] if isinstance(entry, dict)}

    def wait_for(self, test, seconds: float, what: str, every: float = 0.5):
        deadline = time.time() + seconds
        while True:
            value = test()
            if value:
                return value
            if time.time() > deadline:
                raise TimeoutError(f"{what}: not within {seconds:g} s")
            time.sleep(every)

    def wait_status(self, test, seconds: float, what: str):
        return self.wait_for(lambda: (lambda s: s if s is not None and test(s) else None)(self.status()), seconds, what)

    def host_running(self, host: str) -> bool:
        result = docker("inspect", "-f", "{{.State.Running}}", f"{PREFIX}-{host}", check=False)
        return result.stdout.strip() == "true"

    def wait_hosts(self, hosts, seconds: float) -> dict[str, int]:
        codes = {}
        deadline = time.time() + seconds
        for host in hosts:
            result = docker("wait", f"{PREFIX}-{host}", timeout=max(1.0, deadline - time.time()), check=False)
            codes[host] = int(result.stdout.strip() or -1) if result.stdout.strip().lstrip("-").isdigit() else -1
        return codes

    def stop_hosts(self, hosts) -> None:
        for host in hosts:
            docker("exec", f"{PREFIX}-{host}", "touch", "/out/stop", check=False)

    def host_log(self, host: str) -> str:
        result = docker("logs", f"{PREFIX}-{host}", check=False)
        return result.stdout + result.stderr

    def check(self, spec: dict, faketime: str | None = None, timeout: float = 900) -> dict:
        """Runs `_check` in a container with no network that mounts the store and every host's disk read-only."""
        mounts = ["-v", f"{STORE_VOLUME}:/store:ro"]
        for host in self.hosts:
            mounts += ["-v", f"{PREFIX}-out-{host}:/hosts/{host}:ro"]
        command = f"exec python {SCRIPT_IN_IMAGE} _check " + _shell_quote(json.dumps({"run": self.run, **spec}))
        extra = []
        if faketime:
            command = "export LD_PRELOAD=$(ls /usr/lib/*/faketime/libfaketimeMT.so.1); " + command
            extra = ["-e", f"FAKETIME={faketime}", "-e", "DONT_FAKE_MONOTONIC=1"]
        result = docker("run", "--rm", "--label", LABEL, "--network", "none", *mounts, *extra, self.image,
                        "sh", "-c", command, timeout=timeout, check=False)
        return _last_json(result, "_check")

    def exec_json(self, container: str, mode: str, timeout: float = 60) -> dict:
        result = docker("exec", container, "python", SCRIPT_IN_IMAGE, mode, timeout=timeout, check=False)
        return _last_json(result, mode)

    def done_files(self) -> dict:
        mounts = []
        for host in self.hosts:
            mounts += ["-v", f"{PREFIX}-out-{host}:/hosts/{host}:ro"]
        result = docker("run", "--rm", "--label", LABEL, "--network", "none", *mounts, self.image,
                        "python", SCRIPT_IN_IMAGE, "_done", timeout=120, check=False)
        return _last_json(result, "_done")

    def down(self, keep: bool) -> None:
        if not keep:
            remove_everything()


def _shell_quote(text: str) -> str:
    return shlex.quote(text)


def _last_json(result: subprocess.CompletedProcess, what: str) -> dict:
    for line in reversed(result.stdout.strip().splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                break
    raise RuntimeError(f"{what} gave no result (exit {result.returncode}): {(result.stderr or result.stdout)[-1500:]}")


class Sampler:
    """Reads the run's status every second on a thread of its own, and keeps what each rank read when."""

    def __init__(self, cluster: Cluster, every: float = 0.5, streams: bool = False) -> None:
        self.cluster, self.every, self.streams = cluster, every, streams
        self.samples: list[tuple[float, dict]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            status = self.cluster.status()
            if status is not None:
                self.samples.append((time.time(), status))
            self._stop.wait(self.every)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(30)

    def timeline(self, rank: int, since: float = 0.0, until: float = float("inf")) -> list[tuple[float, str]]:
        """The rank's (state, severity) changes as [(seconds after `since`, "state/severity")]."""
        out: list[tuple[float, str]] = []
        for at, status in self.samples:
            if not since <= at <= until:
                continue
            entry = self.cluster.states(status).get(rank)
            said = "absent" if entry is None else f"{entry.get('state')}" + (
                f"/{entry['severity']}" if entry.get("severity") else "") + (
                f" ({entry['phase']})" if entry.get("phase") not in (None, "train") else "") + (
                f" [stream {entry['stream']}]" if self.streams and entry.get("stream") else "")
            if not out or out[-1][1] != said:
                out.append((round(at - since, 1), said))
        return out

    def incident_entries(self, since: float = 0.0, until: float = float("inf")) -> list[tuple[float, dict]]:
        """Every incident of every sample in the window, as (seconds after `since`, the incident)."""
        return [(round(at - since, 1), incident) for at, status in self.samples if since <= at <= until
                for incident in status.get("incidents") or [] if isinstance(incident, dict)]

    def incidents(self, since: float = 0.0, until: float = float("inf")) -> list[tuple[float, str]]:
        out: list[tuple[float, str]] = []
        for at, status in self.samples:
            if not since <= at <= until:
                continue
            kinds = ",".join(sorted(f"{i.get('kind')}:{i.get('assessment', '')}" for i in status.get("incidents") or []))
            kinds = kinds or "none"
            if not out or out[-1][1] != kinds:
                out.append((round(at - since, 1), kinds))
        return out


def _label_state(label: str) -> str:
    """The state of a timeline label ("unresponsive/warning [stream open]" -> "unresponsive")."""
    return label.split(" ")[0].split("/")[0]


def _label_stopped(label: str) -> bool:
    """Whether a timeline label is a stopped rank (is_stopped)."""
    head = label.split(" ")[0]
    return is_stopped({"state": head.split("/")[0], "severity": head.split("/")[1] if "/" in head else None})


def _rows_line(rows: dict) -> tuple[bool, str]:
    """Whether every rank's stored rows equal its hosts' rows, and the numbers."""
    stored = sum(r["store"] for r in rows.values())
    local = sum(r["local"] for r in rows.values())
    lost = sum(r["missing"] for r in rows.values())
    extra = sum(r["extra"] for r in rows.values())
    doubled = sum(r["doubled"] for r in rows.values())
    ok = lost == 0 and extra == 0 and doubled == 0 and stored == local and local > 0
    return ok, f"{stored} rows stored for {local} written, {lost} lost, {extra} not written, {doubled} doubled"


def _ranks_on(hosts: dict[str, list[int]]) -> str:
    return ", ".join(f"{host}: {ranks}" for host, ranks in hosts.items())


# ----------------------------------------------------------------------------------------------------
# The rows. Each returns (verdict, line, evidence): verdict True (PASS), False (FAIL) or None (MEASURED).
# ----------------------------------------------------------------------------------------------------

def row_streams(cluster: Cluster, netem: str | None = None) -> tuple:
    layout = {"host-a": [0, 1], "host-b": [2, 3]}
    cluster.start_server()
    for host, ranks in layout.items():
        # Under netem every rank also pauses for 8 s at step 100 (an evaluation that sends nothing): its stream is
        # quiet, so the server pings it every 2 s and each answer crosses netem's delay and loss.
        pauses = [[rank, 100, 8] for rank in ranks] if netem else []
        cluster.start_host(host, {"ranks": ranks, "world": 4, "steps": 200, "show_qdisc": bool(netem),
                                  "pauses": pauses}, netem=netem)
    sampler = Sampler(cluster, streams=True)
    try:
        started = time.time()
        codes = cluster.wait_hosts(layout, 300)
        trained = time.time() - started
        found = cluster.check({"wait": 120})
    finally:
        sampler.stop()
    # A sender that is there answers the server's keepalive pings, under netem's delay and loss too: no stream
    # of the run is dropped, and the server says no stream ended in an error.
    dropped = sorted({r for r in range(4) for _, s in sampler.timeline(r) if "[stream dropped]" in s})
    errors = [line for line in cluster.server_log().splitlines() if " ended in an error" in line]
    ok, rows = _rows_line(found["rows"])
    states = {r: e.get("state") for r, e in cluster.states().items()}
    problems = []
    if any(codes.values()):
        problems.append(f"host exits {codes}")
    if found["runs"] != [cluster.run]:
        problems.append(f"store runs {found['runs']}")
    if sorted(found["rows"]) != ["0", "1", "2", "3"] or set(states.values()) != {"finished"}:
        problems.append(f"ranks {states}")
    if not found["settled"]:
        problems.append(f"reports {found['looks']}")
    if not found["acked"]:
        problems.append(f"senders not acknowledged to the end: {found['offsets']}")
    if dropped or errors:
        problems.append(f"streams dropped: ranks {dropped}, {errors[:2]}")
    qdisc = {}
    if netem:
        for host in layout:
            said = [x for x in cluster.host_log(host).splitlines() if x.startswith("qdisc: ")]
            words = said[-1].split() if said else []
            sent = words.index("Sent") if "Sent" in words else None
            qdisc[host] = {"packets": int(words[sent + 3]) if sent is not None else None,
                           "dropped": int(words[sent + 6].strip(",")) if sent is not None else None,
                           "line": said[-1] if said else None}
        if not all(q.get("dropped") for q in qdisc.values()):
            problems.append(f"netem dropped nothing: {qdisc}")
    verdict = ok and not problems
    line = (f"{_ranks_on(layout)}; one run; {rows}; every rank finished and judged; no stream dropped; trained "
            f"{trained:.1f} s"
            + "".join(f"; {h}'s netem dropped {q['dropped']} of {q['packets']} packets sent" for h, q in qdisc.items())
            + (f"; {'; '.join(problems)}" if problems else ""))
    return verdict, line, {"layout": layout, "rows": found["rows"], "states": states, "codes": codes, "qdisc": qdisc,
                           "trained_seconds": round(trained, 1), "looks": found["looks"]}


def row_netem(cluster: Cluster) -> tuple:
    return row_streams(cluster, netem="delay 100ms 20ms loss 5%")


def row_cut(cluster: Cluster) -> tuple:
    cut_seconds = 50.0
    layout = {"host-a": [0, 1], "host-b": [2, 3]}
    cluster.start_server()
    for host, ranks in layout.items():
        cluster.start_host(host, {"ranks": ranks, "world": 4, "steps": None, "step_seconds": 0.1})
    sampler = Sampler(cluster, streams=True)
    try:
        cluster.wait_status(lambda s: len([e for e in cluster.states(s).values() if e.get("state") == "active"
                                           and (e.get("last_step") or 0) >= 20]) == 4, 120, "4 ranks active")
        steps_at_cut = {r: e.get("last_step") or 0 for r, e in cluster.states(cluster.read_status()).items()}
        cut = time.time()
        docker("network", "disconnect", NETWORK, f"{PREFIX}-host-b")
        time.sleep(cut_seconds)
        joined = time.time()
        steps_at_join = {r: e.get("last_step") or 0 for r, e in cluster.states(cluster.read_status()).items()}
        docker("network", "connect", "--ip", cluster.hosts["host-b"], "--alias", "host-b", NETWORK, f"{PREFIX}-host-b")
        # Back once its ranks have stored steps taken while the host was cut off.
        back = cluster.wait_status(lambda s: all(cluster.states(s).get(r, {}).get("state") == "active"
                                                 and (cluster.states(s)[r].get("last_step") or 0)
                                                 > steps_at_join.get(r, 0) + 50 for r in (2, 3)), 180,
                                   "host-b's ranks active again past the cut")
        recovered = time.time() - joined
        time.sleep(3)
        cluster.stop_hosts(layout)
        codes = cluster.wait_hosts(layout, 180)
        found = cluster.check({"wait": 120})
        final_status = cluster.read_status()
    finally:
        sampler.stop()
    ok, rows = _rows_line(found["rows"])
    during = {r: sampler.timeline(r, cut, joined) for r in (2, 3)}
    others = {r: sampler.timeline(r, cut, joined) for r in (0, 1)}
    incidents = sampler.incidents(cut, joined + recovered)
    first_stop = {r: next((t for t, s in during[r] if _label_stopped(s)), None) for r in (2, 3)}
    # The keepalive closes the connection: the stream reads dropped, the rank reconnecting (keeping the severity
    # it had as unresponsive) and then lost after --silent-seconds.
    dropped = {r: next((t for t, s in during[r] if "[stream dropped]" in s), None) for r in (2, 3)}
    lost = {r: next((t for t, s in during[r] if _label_state(s) == "lost"), None) for r in (2, 3)}
    named = [(t, i) for t, i in sampler.incident_entries(cut, joined)
             if i.get("kind") == "rank_silent" and i.get("assessment") == "lost_connection"
             and sorted(i.get("lost_ranks") or []) == [2, 3]
             and sorted(e.get("rank") for e in i.get("ranks") or []) == [2, 3]]
    final = {r: e.get("state") for r, e in cluster.states(final_status).items()}
    problems = []
    for r in (2, 3):
        if first_stop[r] is None:
            problems.append(f"rank {r} never read stopped while cut: {during[r]}")
        if dropped[r] is None or dropped[r] > KEEPALIVE_SECONDS + 5:
            problems.append(f"rank {r}'s stream not dropped within {KEEPALIVE_SECONDS + 5:g} s of the cut: {during[r]}")
        if lost[r] is None:
            problems.append(f"rank {r} never read lost while cut: {during[r]}")
    if not named:
        problems.append(f"no rank_silent with lost_connection naming ranks 2 and 3 while cut: {incidents}")
    if any(_label_state(s) != "active" for r in (0, 1) for _, s in others[r]):
        problems.append(f"host-a's ranks left active while host-b was cut: {others}")
    if not all(steps_at_join.get(r, 0) > steps_at_cut.get(r, 0) + 100 for r in (0, 1)):
        problems.append(f"host-a's ranks did not step on while host-b was cut: {steps_at_cut} -> {steps_at_join}")
    if set(final.values()) != {"finished"} or final_status.get("incidents"):
        problems.append(f"after: {final}, incidents {final_status.get('incidents')}")
    if not found["settled"]:
        problems.append(f"reports {found['looks']}")
    if not found["acked"]:
        problems.append(f"senders not acknowledged to the end: {found['offsets']}")
    if any(codes.values()):
        problems.append(f"host exits {codes}")
    verdict = ok and not problems
    line = (f"cut {cut_seconds:g} s: host-b's ranks read {' -> '.join(s for _, s in during[2])} "
            f"(stopped at {first_stop[2]} s, stream dropped at {dropped[2]} s and {dropped[3]} s, lost at {lost[2]} s), "
            f"incidents {' -> '.join(k for _, k in incidents)} (lost_connection naming ranks 2 and 3 at "
            f"{named[0][0] if named else None} s); host-a's ranks active and stepping; active again "
            f"{recovered:.0f} s after the reconnect; {rows}"
            + (f"; {'; '.join(problems)}" if problems else ""))
    return verdict, line, {"during_cut": during, "host_a_during_cut": others, "incidents": incidents,
                           "dropped_seconds": dropped, "lost_seconds": lost,
                           "rank_silent_lost": named[0] if named else None,
                           "recovered_seconds": round(recovered, 1), "final": final, "rows": found["rows"],
                           "codes": codes}


def _ddp_spec(world: int, *, steps, timeout: float = 60, **more) -> dict:
    return {"world": world, "steps": steps, "ddp": {"master": "host-a:29500", "timeout": timeout}, **more}


def _kill_independent(cluster: Cluster) -> tuple[list[str], str, dict]:
    """Ranks that do not talk to each other on two hosts, one host killed: its ranks lost and named in
    rank_silent while the others go on stepping, and the others' captures whole."""
    layout = {"host-a": [0, 1], "host-b": [2, 3]}
    cluster.start_server()
    for host, ranks in layout.items():
        cluster.start_host(host, {"ranks": ranks, "world": 4, "steps": None, "step_seconds": 0.1})
    sampler = Sampler(cluster, streams=True)
    try:
        cluster.wait_status(lambda s: len([e for e in cluster.states(s).values() if e.get("state") == "active"
                                           and (e.get("last_step") or 0) >= 20]) == 4, 120, "4 ranks active")
        killed = time.time()
        docker("kill", f"{PREFIX}-host-b")
        steps_at_kill = {r: e.get("last_step") or 0 for r, e in cluster.states(cluster.read_status()).items()}
        named = cluster.wait_status(lambda s: any(i.get("kind") == "rank_silent" and set(i.get("lost_ranks") or []) == {2, 3}
                                                  for i in s.get("incidents") or []), 60, "rank_silent naming 2 and 3")
        named_after = round(time.time() - killed, 1)
        time.sleep(5)  # the survivors go on stepping beside the lost ranks
        watched = time.time()
        steps_at_watch = {r: e.get("last_step") or 0 for r, e in cluster.states(cluster.read_status()).items()}
        cluster.stop_hosts(["host-a"])
        codes = cluster.wait_hosts(["host-a"], 120)
        found = cluster.check({"wait": 60, "summaries": None})
    finally:
        sampler.stop()
    lines = {r: sampler.timeline(r, killed, watched) for r in range(4)}
    incident = next(i for i in named.get("incidents") or [] if i.get("kind") == "rank_silent")
    rows = found["rows"]
    problems = []
    if any(_label_state(s) != "active" for r in (0, 1) for _, s in lines[r]):
        problems.append(f"the survivors did not stay active: {lines[0]}, {lines[1]}")
    # Stepped on: the survivors' stored steps went on from the kill to the end of the watch (about 7 s at a step
    # every 0.1 s).
    if not all(steps_at_watch.get(r, 0) > steps_at_kill.get(r, 0) + 20 for r in (0, 1)):
        problems.append(f"the survivors did not step on: {steps_at_kill} -> {steps_at_watch}")
    if incident.get("assessment") != "lost_connection":
        problems.append(f"rank_silent assessed {incident.get('assessment')}")
    if not all(rows[str(r)]["local"] > 0 and rows[str(r)]["store"] == rows[str(r)]["local"]
               and rows[str(r)]["missing"] == rows[str(r)]["extra"] == rows[str(r)]["doubled"] == 0 for r in (0, 1)):
        problems.append(f"the survivors' captures not whole: {[rows[str(r)] for r in (0, 1)]}")
    if any(rows[str(r)]["extra"] or rows[str(r)]["doubled"] for r in (2, 3)):
        problems.append(f"the killed host's rows stored that it never wrote or twice: {[rows[str(r)] for r in (2, 3)]}")
    if codes.get("host-a"):
        problems.append(f"host-a exit {codes}")
    say = lambda r: " -> ".join(f"{s}@{t:g}s" for t, s in lines[r])  # noqa: E731
    line = (f"independent ranks, host-b killed: rank 2 read {say(2)}; rank 0 read {say(0)}; rank_silent "
            f"({incident.get('assessment')}) naming lost ranks {incident.get('lost_ranks')} {named_after} s after the "
            f"kill while ranks 0 and 1 stepped on ({steps_at_kill.get(0)} -> {steps_at_watch.get(0)}); their captures "
            f"whole ({rows['0']['local'] + rows['1']['local']} rows); host-b's rows stored "
            f"{rows['2']['store'] + rows['3']['store']} of {rows['2']['local'] + rows['3']['local']} written")
    return problems, line, {"timelines": lines, "rank_silent": incident, "rows": rows, "codes": codes,
                            "steps": {"at_kill": steps_at_kill, "at_watch": steps_at_watch}}


def row_kill(cluster: Cluster, cut_first: bool = False) -> tuple:
    first: tuple = ([], "", {})
    if not cut_first:
        first = _kill_independent(cluster)
        cluster.down(False)
        cluster.__init__(cluster.image, cluster.row)
        cluster.up()
    layout = {"host-a": [0, 1], "host-b": [2, 3]}
    cluster.start_server()
    for host, ranks in layout.items():
        cluster.start_host(host, {"ranks": ranks, **_ddp_spec(4, steps=None, timeout=60), "step_seconds": 0.1})
    sampler = Sampler(cluster, streams=True)
    try:
        cluster.wait_status(lambda s: len([e for e in cluster.states(s).values() if e.get("state") == "active"
                                           and (e.get("last_step") or 0) >= 20]) == 4, 180, "4 ranks active")
        killed = time.time()
        if cut_first:
            docker("network", "disconnect", NETWORK, f"{PREFIX}-host-b")
        docker("kill", f"{PREFIX}-host-b")
        # Watch for longer than the Gloo timeout of the surviving ranks (60 s) and the heartbeat floor (30 s).
        time.sleep(75)
        watched = time.time()
        codes = cluster.wait_hosts(["host-a"], 180)
        found = cluster.check({"wait": 60, "summaries": None})
        final_status = cluster.read_status()
    finally:
        sampler.stop()
    lines = {r: sampler.timeline(r, killed, watched) for r in range(4)}
    incidents = sampler.incidents(killed, watched)
    final = {r: (e.get("state"), e.get("severity")) for r, e in cluster.states(final_status).items()}
    rows = found["rows"]
    whole = all(rows[str(r)]["local"] > 0 and rows[str(r)]["store"] == rows[str(r)]["local"]
                and rows[str(r)]["missing"] == 0 and rows[str(r)]["extra"] == 0 and rows[str(r)]["doubled"] == 0
                for r in (0, 1))
    killed_rows = {r: {"stored": rows[str(r)]["store"], "written": rows[str(r)]["local"],
                       "not_stored": rows[str(r)]["missing"], "doubled": rows[str(r)]["doubled"]} for r in (2, 3)}
    kinds = [k for _, k in incidents]
    problems = []
    if not whole:
        problems.append(f"host-a's captures not whole: {[rows[str(r)] for r in (0, 1)]}")
    if any(rows[str(r)]["extra"] or rows[str(r)]["doubled"] for r in (2, 3)):
        problems.append(f"host-b's rows stored that it never wrote or twice: {killed_rows}")
    named = [i for i in final_status.get("incidents") or [] if i.get("kind") in ("rank_silent", "job_stalled")]
    # Killed, or cut off first (nothing closed: the server's keepalive closes host-b's connections), host-b's ranks
    # are lost. The survivors raise in their collective (at once when host-b's connections close, at Gloo's 60 s
    # timeout when they were cut first) and close their sessions with the error, so no rank is active and the run
    # reads job_stalled with lost_connection naming the lost ranks.
    if not all(final.get(r, ("",))[0] == "lost" for r in (2, 3)):
        problems.append(f"host-b's ranks not lost: {final}")
    verdict_named = [(i.get("kind"), i.get("assessment"), sorted(i.get("lost_ranks") or [])) for i in named]
    if verdict_named != [("job_stalled", "lost_connection", [2, 3])]:
        problems.append(f"the run's verdict {verdict_named}, not job_stalled with lost_connection naming ranks 2 and 3")
    done = cluster.done_files().get("host-a") or {}
    raised = {r: json.loads(done[str(r)]).get("error") if str(r) in done else None for r in (0, 1)}
    ended = {r: cluster.states(final_status).get(r, {}).get("ended") for r in (0, 1)}
    if not all((ended[r] or {}).get("state") == "closed" and (ended[r] or {}).get("outcome") == "raised"
               and raised[r] for r in (0, 1)):
        problems.append(f"the survivors did not raise and close their sessions so: ended {ended}, raised {raised}")
    if codes.get("host-a") != 1:
        problems.append(f"host-a exit {codes.get('host-a')}, not 1 (its ranks raised)")
    problems = first[0] + problems
    verdict = not problems
    say = lambda r: " -> ".join(f"{s}@{t:g}s" for t, s in lines[r])  # noqa: E731
    line = ((f"{first[1]}; then " if first[1] else "") + f"a Gloo job, {'cut, then ' if cut_first else ''}killed "
            f"host-b; rank 2 read {say(2)}; rank 0 read {say(0)} (its training raised "
            f"{(raised[0] or 'nothing').split('] ')[-1][:60]!r}, its session ended {(ended[0] or {}).get('outcome')}); "
            f"incidents {' -> '.join(kinds)}; at the end {verdict_named}; host-a's captures "
            f"{'whole' if whole else 'NOT whole'}; host-b's rows "
            f"stored {sum(v['stored'] for v in killed_rows.values())} of {sum(v['written'] for v in killed_rows.values())} "
            f"written; host-a exit {codes.get('host-a')}"
            + (f"; {'; '.join(problems)}" if problems else ""))
    return verdict, line, {"timelines": lines, "incidents": incidents, "final": final, "rows": rows,
                           "final_incidents": named, "codes": codes, "survivors_raised": raised,
                           "survivors_ended": ended, "independent": first[2]}


def row_cut_then_kill(cluster: Cluster) -> tuple:
    return row_kill(cluster, cut_first=True)


def row_server_restart(cluster: Cluster) -> tuple:
    layout = {"host-a": [0, 1], "host-b": [2, 3]}
    cluster.start_server()
    for host, ranks in layout.items():
        cluster.start_host(host, {"ranks": ranks, "world": 4, "steps": None, "step_seconds": 0.1})
    took = {}

    def all_past(steps: dict) -> callable:
        return lambda s: all(cluster.states(s).get(r, {}).get("state") == "active"
                             and (cluster.states(s)[r].get("last_step") or 0) > steps.get(r, 0) + 30 for r in range(4))

    cluster.wait_status(lambda s: len([e for e in cluster.states(s).values() if e.get("state") == "active"
                                       and (e.get("last_step") or 0) >= 20]) == 4, 120, "4 ranks active")
    for count, how in enumerate(("sigterm", "sigkill"), 2):
        before = {r: e.get("last_step") or 0 for r, e in cluster.states().items()}
        written = cluster.read_status().get("written_at_ms")
        at = time.time()
        if how == "sigterm":
            docker("restart", "-t", "60", SERVER, timeout=120)
        else:
            docker("kill", SERVER)
            time.sleep(5)  # training goes on with no server
            docker("start", SERVER)
        cluster.wait_for(lambda: cluster.server_log().count("listening on") >= count, 60, f"the server's start {count}")
        cluster.wait_status(lambda s: s.get("written_at_ms") != written and all_past(before)(s), 240,
                            f"every rank active again after the {how} restart")
        took[how] = round(time.time() - at, 1)
    cluster.stop_hosts(layout)
    codes = cluster.wait_hosts(layout, 180)
    found = cluster.check({"wait": 120})
    ok, rows = _rows_line(found["rows"])
    final = {r: e.get("state") for r, e in cluster.states().items()}
    problems = []
    if set(final.values()) != {"finished"}:
        problems.append(f"after: {final}")
    if not found["settled"]:
        problems.append(f"reports {found['looks']}")
    if any(codes.values()):
        problems.append(f"host exits {codes}")
    verdict = ok and not problems
    line = (f"restarted with SIGTERM (ranks active and storing again {took['sigterm']:g} s after) and with SIGKILL "
            f"and a start 5 s later ({took['sigkill']:g} s); {rows}; every rank finished and judged"
            + (f"; {'; '.join(problems)}" if problems else ""))
    return verdict, line, {"recovered_seconds": took, "rows": found["rows"], "final": final, "codes": codes,
                           "looks": found["looks"], "final_entries": cluster.states()}


def row_clocks(cluster: Cluster) -> tuple:
    """Rank 0 on a true clock, rank 1 two hours ahead, rank 2 ninety minutes behind. Ranks 0 and 1 pause
    in an evaluation phase for 14 s at step 60 with no sign of work (the pause limit is 6 s). Rank 3 trains
    steps 0 to 79 on host-a (true clock), closes, and is started again on host-d (three hours behind) from
    step 40 to 119, as a job resumed from a checkpoint on another node: its second attempt's number, a
    time in ms on that host's clock, is lower than its first's."""
    cluster.start_server()
    common = {"world": 4, "step_seconds": 0.1, "pauses": [[0, 60, 14], [1, 60, 14]]}
    cluster.start_host("host-a", {"ranks": [0, 3], "steps": 160, "steps_by_rank": {"3": 80}, **common})
    cluster.start_host("host-b", {"ranks": [1], "steps": 160, **common}, faketime="+2h")
    cluster.start_host("host-c", {"ranks": [2], "steps": 160, **common}, faketime="-90m")
    sampler = Sampler(cluster)
    try:
        cluster.wait_status(lambda s: len([e for e in cluster.states(s).values() if e.get("state") == "active"]) == 4,
                            120, "4 ranks active")
        t0 = time.time()
        # Rank 3's first attempt ends at step 79; then it starts again on host-d.
        cluster.wait_for(lambda: "3" in (cluster.done_files().get("host-a") or {}), 120, "rank 3's first attempt done",
                         every=2.0)
        cluster.start_host("host-d", {"ranks": [3], "steps": 80, "start_step": 40, "world": 4, "step_seconds": 0.1},
                           faketime="-3h")
        # After the pauses (each check starts an interpreter that imports torch, which would slow the
        # status samples above): a reader on the server's clock and one 10 minutes ahead, the run live.
        cluster.wait_status(lambda s: (cluster.states(s).get(0, {}).get("last_step") or 0) >= 75, 120, "the pauses over")
        reader_true = cluster.check({"wait": 0, "summaries": None, "view": True})
        reader_ahead = cluster.check({"wait": 0, "summaries": None, "view": True}, faketime="+10m")
        reader_behind = cluster.check({"wait": 0, "summaries": None, "view": True}, faketime="-10m")
        codes = cluster.wait_hosts(["host-a", "host-b", "host-c", "host-d"], 300)
        found = cluster.check({"wait": 120, "evidence": True, "attempt_files": True})
    finally:
        sampler.stop()
    done = cluster.done_files()
    first = json.loads(done["host-a"]["3"])["attempt"]
    second = json.loads(done["host-d"]["3"])["attempt"]
    status = cluster.read_status()
    entry3 = cluster.states(status).get(3, {})
    timelines = {r: sampler.timeline(r, t0) for r in range(4)}

    def pause_line(rank: int) -> list:
        """When the rank was first seen in its evaluation phase, first read paused, first read silent
        (suspected), and active in training again: seconds after t0."""
        line = timelines[rank]
        start = next((t for t, s in line if "(eval)" in s), None)
        paused = next((t for t, s in line if start is not None and t >= start and s.startswith("paused")), None)
        stop = next((t for t, s in line if start is not None and t > start and s.startswith("silent")), None)
        back = next((t for t, s in line if stop is not None and t > stop and s == "active"), None)
        return [start, paused, stop, back]

    pauses = {r: pause_line(r) for r in (0, 1)}
    ok, rows = _rows_line(found["rows"])
    problems = []
    if any(codes.values()):
        problems.append(f"host exits {codes}")
    if not second < first:
        problems.append(f"the second attempt's number {second} is not below the first's {first}")
    if entry3.get("attempt") != second or entry3.get("last_step") != 119 or entry3.get("state") != "finished":
        problems.append(f"rank 3 in the status: {entry3}")
    report3 = found["reports"].get("3") or {}
    if report3.get("attempt") != second or report3.get("last_step") != 119:
        problems.append(f"rank 3's report: {report3}")
    if found["evidence"]["differences"]:
        problems.append(f"{len(found['evidence']['differences'])} differences from build_evidence: "
                        f"{found['evidence']['differences'][:3]}")
    for rank in (2,):
        if any(_label_state(s) in ("silent", "unresponsive", "lost") for _, s in timelines[rank]):
            problems.append(f"rank {rank} (clock 90 min behind) read stopped: {timelines[rank]}")
    if None in pauses[0] or None in pauses[1] or max(abs(a - b) for a, b in zip(pauses[0], pauses[1])) > 2.0:
        problems.append(f"the pause on a clock 2 h ahead is not judged as on a true clock: {pauses}")
    if set(e.get("state") for e in cluster.states(status).values()) != {"finished"}:
        problems.append(f"after: {cluster.states(status)}")
    if "status_old" in ((reader_true.get("view") or {}).get("reasons") or []):
        problems.append("a reader on the server's clock called the live status old")
    order = found.get("attempt_order_across") or {}
    # The moved clocks, read from the attempt numbers (each a time in ms on its host's clock, taken at init
    # within a second or two of each other): host-b's 2 h ahead of host-a's, host-c's 90 min behind.
    attempts = {r: found["rows"][str(r)]["attempts"][0] for r in (0, 1, 2)}
    offsets = {"host-b": attempts[1] - attempts[0], "host-c": attempts[2] - attempts[0]}
    if abs(offsets["host-b"] - 7_200_000) > 30_000 or abs(offsets["host-c"] + 5_400_000) > 30_000:
        problems.append(f"the hosts' clocks are not where they were set: {offsets} ms from host-a's")
    def old(reader: dict) -> str:
        """Whether a one-shot reader called the live run's status old (its clock against the status's
        written_at_ms; the other reasons of its run state are timing: a report one part behind the store)."""
        view = reader.get("view") or {}
        return (f"status_old ({view.get('not_written_for_seconds')} s)" if "status_old" in (view.get("reasons") or [])
                else "no status_old")
    verdict = ok and not problems
    line = (f"clocks moved {offsets['host-b']} ms (host-b) and {offsets['host-c']} ms (host-c) from host-a's; "
            f"rank 1 (+2 h) in eval at {pauses[1][0]} s, paused at {pauses[1][1]} s, suspected at {pauses[1][2]} s, "
            f"active at {pauses[1][3]} s, as rank 0 on a true clock {pauses[0]}; rank 2 (-90 min) never stopped; "
            f"rank 3 resumed on a host 3 h "
            f"behind: attempt {second} < {first}, the newest in the status and its report (last step 119); reports "
            f"= build_evidence on the files in the store's attempt order; the files alone order rank 3's attempts "
            f"{order.get('order')} ({order.get('how')}, by each host's clock) and so end rank 3 at step "
            f"{order.get('files_last_step')} with {order.get('files_records')} records, the store at "
            f"{order.get('store_last_step')} with {order.get('store_records')}; one look at the live run by a reader "
            f"10 min ahead: {old(reader_ahead)}, 10 min behind: {old(reader_behind)}, on the server's clock: "
            f"{old(reader_true)}; {rows}"
            + (f"; {'; '.join(problems)}" if problems else ""))
    return verdict, line, {"attempts": {"first": first, "second": second}, "rank3_status": entry3, "offsets": offsets,
                           "pauses": pauses, "timelines": timelines, "attempt_order_across": order,
                           "reader_true": reader_true.get("view"), "reader_ahead": reader_ahead.get("view"),
                           "reader_behind": reader_behind.get("view"),
                           "evidence": found["evidence"], "rows": found["rows"], "codes": codes}


def row_judge_elsewhere(cluster: Cluster) -> tuple:
    layout = {"host-a": [0, 1], "host-b": [2, 3]}
    cluster.start_server()
    seeded = {"nan_loss": [[1, 60]], "spikes": [[2, 90]], "grads": True}
    for host, ranks in layout.items():
        cluster.start_host(host, {"ranks": ranks, "world": 4, "steps": 150, **seeded})
    codes = cluster.wait_hosts(layout, 300)
    found = cluster.check({"wait": 120, "evidence": True})
    ok, rows = _rows_line(found["rows"])
    evidence = found["evidence"]
    problems = []
    if any(codes.values()):
        problems.append(f"host exits {codes}")
    if not found["settled"]:
        problems.append(f"reports {found['looks']}")
    if evidence["differences"]:
        problems.append(f"{len(evidence['differences'])} differences: {evidence['differences'][:4]}")
    if not any(evidence["kinds"].values()):
        problems.append("no incident on any rank: the comparison compared nothing raised")
    verdict = ok and not problems
    line = (f"incidents by rank {evidence['kinds']}; every rank's report, the all-ranks view (kind checks, run state "
            f"{evidence['run_state']}) and the cross-rank object equal build_evidence and the Python functions on "
            f"the hosts' files ({evidence['compared']} values compared"
            + (f"; none expected and none read: {', '.join(evidence['not_compared'])}" if evidence['not_compared'] else "")
            + f"); {rows}"
            + (f"; {'; '.join(problems)}" if problems else ""))
    return verdict, line, {"evidence": evidence, "rows": found["rows"], "codes": codes}


def row_replica_and_duplicates(cluster: Cluster) -> tuple:
    layout = {"host-a": [0, 1], "host-b": [2, 3]}
    cluster.start_server()
    spec = _ddp_spec(4, steps=40, timeout=120, lr=0.0, control=True, plants=[[2, 12, "0.weight"]],
                     duplicates=[[3, 15, 0]], every=2)
    for host, ranks in layout.items():
        cluster.start_host(host, {"ranks": ranks, **spec})
    codes = cluster.wait_hosts(layout, 300)
    found = cluster.check({"wait": 120, "evidence": True})
    status = cluster.read_status()
    replica = status.get("replica") or {}
    drifts = [i for i in replica.get("replica_drift") or [] if i.get("step") == 12]
    other_drifts = [i.get("step") for i in replica.get("replica_drift") or [] if i.get("step") != 12]
    attribution = [a for a in replica.get("attribution") or [] if a.get("step") == 12]
    duplicates = status.get("duplicate_batches") or {}
    ok, rows = _rows_line(found["rows"])
    problems = []
    if any(codes.values()):
        problems.append(f"host exits {codes}")
    if len(drifts) != 1 or drifts[0].get("parameters") != ["0.weight"]:
        problems.append(f"replica_drift at step 12: {drifts}")
    if other_drifts:
        problems.append(f"replica_drift at steps {other_drifts} where none was planted")
    if not attribution or not all(a.get("outliers") == [2] for a in attribution):
        problems.append(f"attribution at step 12 not rank 2 in every entry: {attribution}")
    if not found["settled"]:
        problems.append(f"reports {found['looks']}")
    if not found["acked"]:
        problems.append(f"senders not acknowledged to the end: {found['offsets']}")
    if duplicates.get("step") != 15 or sorted(duplicates.get("ranks") or []) != [0, 3]:
        problems.append(f"duplicate_batches: {duplicates}")
    if found["evidence"]["differences"]:
        problems.append(f"differences from the Python functions: {found['evidence']['differences'][:3]}")
    verdict = ok and not problems
    line = (f"Gloo DDP over {_ranks_on(layout)}; replica_drift at step 12 on {drifts[0].get('parameters') if drifts else None}"
            f", attributed to {[a.get('outliers') for a in attribution]}; duplicate_batches at step "
            f"{duplicates.get('step')} naming ranks {duplicates.get('ranks')}; the status equals the Python functions "
            f"on the hosts' files; {rows}" + (f"; {'; '.join(problems)}" if problems else ""))
    return verdict, line, {"replica_drift": drifts, "attribution": attribution, "duplicate_batches": duplicates,
                           "evidence": found["evidence"], "rows": found["rows"], "codes": codes}


def row_scale(cluster: Cluster, sizes=(32, 64)) -> tuple:
    results = {}
    for size in sizes:
        if size != sizes[0]:
            cluster.down(False)
            cluster.__init__(cluster.image, cluster.row)
            cluster.up()
        results[size] = _scale_once(cluster, size)
    lines = []
    for size, r in results.items():
        lines.append(f"{size} ranks: server {r['server']['cpu_mean']}% CPU mean ({r['server']['cpu_max']}% max), "
                     f"{r['server']['rss_max_mb']} MB at most; judge {r['judge']['cpu_mean']}% ({r['judge']['cpu_max']}%"
                     f" max), {r['judge']['rss_max_mb']} MB; a report behind the newest stored step by "
                     f"{r['lag_steps_median']} steps (median; {r['lag_steps_max']} at most; a step every "
                     f"{r['seconds_a_step']} s) while training; every report current {r['settle_seconds']} s after "
                     f"the last rank closed; rank hosts {', '.join(r['hosts_memory_at_30s'] or [])}; {r['rows']}")
    return None, "; ".join(lines), results


def _scale_once(cluster: Cluster, size: int) -> dict:
    hosts = HOSTS[:4]
    per = size // len(hosts)
    layout = {host: list(range(i * per, (i + 1) * per)) for i, host in enumerate(hosts)}
    cluster.start_server()
    for host, ranks in layout.items():
        cluster.start_host(host, {"ranks": ranks, "world": size, "steps": 300, "step_seconds": 0.2, "every": 10})
    samples, reports = [], []
    previous = None
    began = time.time()
    hosts_memory = None
    while any(cluster.host_running(h) for h in hosts):
        if hosts_memory is None and time.time() - began > 30:
            said = docker("stats", "--no-stream", "--format", "{{.Name}} {{.MemUsage}} {{.CPUPerc}}", check=False).stdout
            hosts_memory = said.strip().splitlines()
        procs = cluster.exec_json(SERVER, "_procs")
        if previous is not None:
            dt = procs["now"] - previous["now"]
            row = {}
            for role in ("server", "judge"):
                a = previous["roles"].get(role)
                b = procs["roles"].get(role)
                if a and b and dt > 0:
                    row[role] = {"cpu": 100.0 * (b["ticks"] - a["ticks"]) / procs["hz"] / dt, "rss_mb": b["rss_kb"] / 1024}
            samples.append(row)
        previous = procs
        try:
            seen = cluster.exec_json(SERVER, f"_reports")
        except RuntimeError:
            seen = None
        if seen and seen.get("run") == cluster.run:
            gaps = [v["stored"] - v["report"] for v in seen["ranks"].values()
                    if v.get("stored") is not None and v.get("report") is not None]
            reports.append(max(gaps) if gaps else None)
        time.sleep(2)
    done = cluster.done_files()
    closed = max(json.loads(v)["closed_at"] for host in done.values() for v in host.values())
    periods = sorted((json.loads(v)["closed_at"] - json.loads(v)["started_at"]) / max(1, json.loads(v)["steps"])
                     for host in done.values() for v in host.values())
    period = periods[len(periods) // 2]
    lasts = {int(r): json.loads(v)["last_step"] for host in done.values() for r, v in host.items()}
    settle = None
    deadline = time.time() + 300
    while time.time() < deadline:
        seen = cluster.exec_json(SERVER, "_reports")
        if seen.get("run") == cluster.run and all((seen["ranks"].get(str(r)) or {}).get("report") == last
                                                  for r, last in lasts.items()):
            settle = round(seen["now"] - closed, 1)
            break
        time.sleep(0.5)
    found = cluster.check({"wait": 120})
    _, rows = _rows_line(found["rows"])

    def summary(role: str) -> dict:
        cpu = [s[role]["cpu"] for s in samples if role in s]
        rss = [s[role]["rss_mb"] for s in samples if role in s]
        return {"cpu_mean": round(sum(cpu) / len(cpu), 1) if cpu else None, "cpu_max": round(max(cpu), 1) if cpu else None,
                "rss_max_mb": round(max(rss)) if rss else None}

    gaps = sorted(g for g in reports if g is not None)
    return {"ranks": size, "layout": {h: len(r) for h, r in layout.items()}, "server": summary("server"),
            "judge": summary("judge"), "lag_steps_median": gaps[len(gaps) // 2] if gaps else None,
            "lag_steps_max": gaps[-1] if gaps else None, "seconds_a_step": round(period, 3),
            "settle_seconds": settle, "rows": rows, "hosts_memory_at_30s": hosts_memory,
            "rows_by_rank": {r: {k: v for k, v in x.items() if k in ("local", "store", "missing", "doubled")}
                             for r, x in found["rows"].items()}}


ROW_FUNCTIONS = {"1": row_streams, "2": row_netem, "3": row_cut, "4": row_kill, "4b": row_cut_then_kill,
                 "5": row_server_restart, "6": row_clocks, "7": row_judge_elsewhere,
                 "8": row_replica_and_duplicates, "9": row_scale}


def run_rows(rows: list[str], image: str, keep: bool, report: dict, scale: tuple[int, ...]) -> bool:
    names = {row[0]: row[1] for row in ROWS}
    every_ok = True
    for row in rows:
        cluster = Cluster(image, row)
        began = time.time()
        try:
            cluster.up()
            function = ROW_FUNCTIONS[row]
            verdict, line, evidence = function(cluster, scale) if row == "9" else function(cluster)
        except Exception as error:  # noqa: BLE001  a row that cannot finish is a failed row, said in one line
            verdict, line, evidence = False, f"{type(error).__name__}: {error}", {
                "server_log": cluster.server_log()[-4000:] if _container_exists(SERVER) else None,
                "host_logs": {h: cluster.host_log(h)[-3000:] for h in cluster.hosts if _container_exists(f"{PREFIX}-{h}")}}
        finally:
            if not keep:
                cluster.down(False)
        word = {True: "PASS", False: "FAIL", None: "MEASURED"}[verdict]
        every_ok &= verdict is not False
        print(f"row {row} {names[row]}: {word} ({time.time() - began:.0f} s) {line}", flush=True)
        report.setdefault("rows", []).append({"row": row, "name": names[row], "verdict": word, "line": line,
                                              "seconds": round(time.time() - began, 1), "run": cluster.run,
                                              "evidence": evidence})
    return every_ok


def _container_exists(name: str) -> bool:
    return docker("inspect", name, check=False).returncode == 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] and argv[0] in INSIDE:
        return INSIDE[argv[0]](json.loads(argv[1]) if len(argv) > 1 else {})
    parser = argparse.ArgumentParser(
        prog="multi_host_check.py", description="Training ranks on several Docker hosts, one server and judge on "
        "another: each row seeds a condition and checks the report. Exit 1 when a checked row fails.")
    parser.add_argument("--rows", default=",".join(ROW_IDS), help=f"rows to run, of {','.join(ROW_IDS)} (all)")
    parser.add_argument("--runs", type=int, default=1, help="run the rows this many times (1)")
    parser.add_argument("--image", default=IMAGE, help=f"the image's tag ({IMAGE})")
    parser.add_argument("--no-build", action="store_true", help="use the image as it is")
    parser.add_argument("--scale", default="32,64", help="row 9's numbers of ranks (32,64)")
    parser.add_argument("--report", help="write every row's evidence to this JSON file")
    parser.add_argument("--keep", action="store_true", help="leave the last row's containers and volumes")
    parser.add_argument("--remove-build-cache", action="store_true",
                        help="at the end, also remove the cargo volumes the build keeps")
    parser.add_argument("--list", action="store_true", help="print the rows and exit, without Docker")
    args = parser.parse_args(argv)
    if args.list:
        for row, name, what in ROWS:
            print(f"row {row} {name}: {what}")
        return 0
    rows = [r.strip() for r in args.rows.split(",") if r.strip()]
    unknown = [r for r in rows if r not in ROW_IDS]
    if unknown or args.runs < 1:
        parser.error(f"unknown rows {unknown}" if unknown else "--runs must be 1 or more")
    if shutil.which("docker") is None:
        print("multi_host_check.py: docker is not on PATH", file=sys.stderr)
        return 2
    scale = tuple(int(n) for n in args.scale.split(",") if n.strip())
    report: dict = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rows": []}
    try:
        remove_everything()
        if not args.no_build:
            build(args.image)
        ok = True
        for run in range(args.runs):
            if args.runs > 1:
                print(f"run {run + 1} of {args.runs}", flush=True)
            ok &= run_rows(rows, args.image, args.keep, report, scale)
    finally:
        if not args.keep:
            remove_everything(build_cache=args.remove_build_cache)
        if args.report:
            Path(args.report).write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------------
# Inside the containers.
# ----------------------------------------------------------------------------------------------------

def rank_host_main(spec: dict) -> int:
    """One host's ranks: torch and tensorquill imported once, then one child process forked a rank, so the
    ranks share those pages (a separate interpreter a rank is about 200 MB here)."""
    import torch  # noqa: F401  imported before the fork on purpose
    import tensorquill  # noqa: F401

    if threading.active_count() > 1:
        print(f"rank host: {threading.active_count()} threads before the fork", flush=True)
    children: dict[int, int] = {}
    for rank in spec["ranks"]:
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                code = _rank_child(spec, rank)
            except BaseException as error:  # noqa: BLE001  said, then the child's exit code says it
                print(f"rank {rank}: {type(error).__name__}: {error}", flush=True)
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(code)
        children[pid] = rank
    worst = 0
    while children:
        pid, status = os.wait()
        rank = children.pop(pid)
        code = os.waitstatus_to_exitcode(status)
        print(f"rank {rank} exited {code}", flush=True)
        worst = max(worst, code if code > 0 else (1 if code < 0 else 0))
    if spec.get("show_qdisc"):
        shown = subprocess.run(["tc", "-s", "qdisc", "show", "dev", "eth0"], capture_output=True, text=True)
        print("qdisc: " + " ".join(shown.stdout.split()), flush=True)
    return worst


def _rank_child(spec: dict, rank: int) -> int:
    import torch
    import tensorquill
    from tensorquill.flight import offset_path, read_offset

    torch.set_num_threads(1)
    world = spec["world"]
    os.environ.update({"RANK": str(rank), "WORLD_SIZE": str(world), "LOCAL_RANK": str(spec["ranks"].index(rank))})
    ddp = spec.get("ddp")
    group = None
    if ddp:
        import torch.distributed as dist
        from datetime import timedelta

        dist.init_process_group("gloo", init_method=f"tcp://{ddp['master']}", rank=rank, world_size=world,
                                timeout=timedelta(seconds=ddp["timeout"]))
        group = dist.group.WORLD
    torch.manual_seed(0 if ddp else rank)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Linear(8, 1, bias=False))
    base = {name: p.detach().clone() for name, p in model.named_parameters()}
    net = model
    if ddp:
        from torch.nn.parallel import DistributedDataParallel

        net = DistributedDataParallel(model)
    optimizer = torch.optim.SGD(net.parameters(), lr=spec["lr"])
    start = int(spec.get("start_step") or 0)
    steps = (spec.get("steps_by_rank") or {}).get(str(rank), spec["steps"])
    events = {key: {(a, b): c for a, b, *rest in spec.get(key) or [] for c in [rest[0] if rest else True]}
              for key in ("pauses", "plants", "duplicates", "nan_loss", "spikes")}
    options = {"run_id": spec["run"], "every": spec["every"], "auto_step": False, "endpoint": spec["endpoint"],
               "heartbeat_seconds": spec["heartbeat"], "start_step": start}
    if group is not None:
        options.update(replica_group=group, replica_every=1)
    if spec.get("grads"):
        options.update(grads=True, weights=True)
    stop = Path("/out/stop")
    batch = 8
    done: dict = {"rank": rank, "host": spec["host"], "first_step": start, "last_step": None, "steps": 0,
                  "started_at": time.time()}
    code = 0
    try:
        with tensorquill.init(model, **options) as session:
            done["attempt"] = session.attempt
            step = start
            while (step < start + steps) if steps is not None else not stop.exists():
                if (rank, step) in events["pauses"]:
                    with session.phase("eval"):
                        time.sleep(float(events["pauses"][(rank, step)]))
                generator = torch.Generator().manual_seed(rank * 100_003 + step)
                x = torch.randn(batch, 4, generator=generator)
                source = int(events["duplicates"].get((rank, step), rank))
                session.data([(step * world + source) * batch + i for i in range(batch)], epoch=0, data_rank=rank)
                optimizer.zero_grad(set_to_none=True)
                loss = net(x).pow(2).mean()
                if (rank, step) in events["spikes"]:
                    loss = loss * 1e4
                loss.backward()
                session.log({"train/loss": float("nan") if (rank, step) in events["nan_loss"] else loss})
                optimizer.step()
                if spec.get("control"):
                    with torch.no_grad():
                        params = dict(model.named_parameters())
                        for name, value in base.items():
                            params[name].copy_(value)
                        planted = events["plants"].get((rank, step))
                        if planted:
                            params[planted].view(-1)[0].add_(0.25)
                session.step(step)
                done["last_step"], done["steps"] = step, done["steps"] + 1
                step += 1
                time.sleep(spec["step_seconds"])
    except BaseException as error:  # noqa: BLE001  a Gloo peer gone, say: written to the done file
        done["error"] = f"{type(error).__name__}: {error}"[:500]
        code = 1
    done["closed_at"] = time.time()
    files = sorted(Path("tensorquill-out").glob(f"{spec['run']}.rank{rank}.jsonl"))
    if files:
        done["file_bytes"] = files[0].stat().st_size
        try:
            done["acked_bytes"] = read_offset(offset_path(files[0]))
        except Exception as error:  # noqa: BLE001
            done["acked_bytes"] = f"{type(error).__name__}: {error}"
    scratch = Path(f"/out/.done.rank{rank}.json")
    scratch.write_text(json.dumps(done), encoding="utf-8")
    os.replace(scratch, f"/out/done.rank{rank}.json")
    print(f"rank {rank}: {json.dumps(done)}", flush=True)
    if group is not None and code == 0:
        try:
            import torch.distributed as dist

            dist.destroy_process_group()
        except Exception:  # noqa: BLE001
            pass
    return code


def done_main(spec: dict) -> int:
    out: dict = {}
    for folder in sorted(Path("/hosts").glob("*")):
        for path in sorted(folder.glob("done.rank*.json")):
            out.setdefault(folder.name, {})[path.name[len("done.rank"):-len(".json")]] = path.read_text(encoding="utf-8")
    print(json.dumps(out))
    return 0


def procs_main(spec: dict) -> int:
    """The server's and the judge's CPU time (ticks) and resident memory, from /proc, in the server's container."""
    roles: dict = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(bytes(1), b" ").decode("utf-8", "replace")
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            status = (entry / "status").read_text()
        except OSError:
            continue
        rss = next((int(line.split()[1]) for line in status.splitlines() if line.startswith("VmRSS:")), 0)
        ticks = int(fields[11]) + int(fields[12])  # utime and stime
        if "tensorquill-server" in command.split(" ")[0]:
            role = "server"
        elif "-m tensorquill serve" in command:
            role = "judge"
        else:
            continue
        roles[role] = {"pid": int(entry.name), "ticks": ticks, "rss_kb": rss}
    print(json.dumps({"now": time.time(), "hz": os.sysconf("SC_CLK_TCK"), "roles": roles}))
    return 0


def reports_main(spec: dict) -> int:
    """Each rank's report's last step beside the newest stored step, for the newest run of the store."""
    runs = sorted(Path("/store/runs").glob("*"), key=lambda p: p.stat().st_mtime) if Path("/store/runs").is_dir() else []
    out: dict = {"now": time.time(), "run": runs[-1].name if runs else None, "ranks": {}}
    for folder in (runs[-1].glob("rank=*") if runs else []):
        rank = folder.name.split("=", 1)[1]
        stored = None
        for part in folder.glob("attempt=*/part-*.parquet"):
            try:
                last = int(part.stem.split("-")[2])
            except (IndexError, ValueError):
                continue
            stored = last if stored is None else max(stored, last)
        report = None
        try:
            report = json.loads((folder / "incidents.json").read_text(encoding="utf-8")).get("last_step")
        except (OSError, ValueError):
            pass
        out["ranks"][rank] = {"stored": stored, "report": report}
    print(json.dumps(out))
    return 0


def check_main(spec: dict) -> int:
    """The store against the hosts' own files, and (with `evidence`) the reports against build_evidence."""
    from tensorquill import evidence as ev

    store = Path("/store") / "runs"
    run_dir = store / spec["run"]
    summaries = spec.get("summaries", ["finished"])
    deadline = time.time() + float(spec.get("wait") or 0)
    while True:
        status = _read_json(run_dir / "watchdog.json")
        looks = {}
        for folder in sorted(run_dir.glob("rank=*")):
            looks[folder.name.split("=", 1)[1]] = ev.read_server_report(folder)["state"]
        settled = bool(looks) and all(v == "current" for v in looks.values()) and (
            summaries is None or (status or {}).get("summary") in summaries)
        if settled or time.time() >= deadline:
            break
        time.sleep(1)
    local = _local_files(spec["run"])
    out: dict = {"settled": settled, "looks": looks, "summary": (status or {}).get("summary"),
                 "runs": sorted(p.name for p in store.iterdir()) if store.is_dir() else []}
    out["rows"], out["offsets"] = _rows_compare(run_dir, local)
    out["acked"] = all(o.get("acked") == o.get("size") for o in out["offsets"].values())
    out["reports"] = {}
    for folder in sorted(run_dir.glob("rank=*")):
        report = _read_json(folder / "incidents.json") or {}
        out["reports"][folder.name.split("=", 1)[1]] = {"attempt": report.get("attempt"),
                                                        "last_step": report.get("last_step")}
    if spec.get("view"):
        view = ev.all_ranks_evidence(run_dir)
        out["view"] = {"run_state": (view.get("run_state") or {}).get("state"),
                       "reasons": [r.get("code") or r.get("reason") for r in (view.get("run_state") or {}).get("reasons") or []
                                   if isinstance(r, dict)],
                       "not_written_for_seconds": (view.get("watchdog") or {}).get("not_written_for_seconds")}
    if spec.get("attempt_files"):
        out["attempt_order_across"] = _attempt_order_across(local)
    if spec.get("evidence"):
        out["evidence"] = _evidence_compare(run_dir, local, status)
    print(json.dumps(out, default=str))
    return 0


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _local_files(run: str) -> dict[int, list[Path]]:
    """Each rank's records files on every host's disk."""
    out: dict[int, list[Path]] = {}
    for path in sorted(Path("/hosts").glob(f"*/tensorquill-out/{run}.rank*.jsonl")):
        rank = int(path.name[len(run) + len(".rank"):-len(".jsonl")])
        out.setdefault(rank, []).append(path)
    return out


def _lines(path: Path) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                records.append(json.loads(line))
            except ValueError:
                pass  # a torn last line: never sent, never stored
    return records


def _rows_compare(run_dir: Path, local: dict[int, list[Path]]) -> tuple[dict, dict]:
    """Each rank's training rows, by (attempt, step), on the hosts' disks and in the store's parts."""
    from collections import Counter

    import pyarrow.parquet as pq
    from tensorquill.flight import offset_path, read_offset
    from tensorquill.identity import is_scalar_record

    ranks = set(local) | {int(f.name.split("=", 1)[1]) for f in run_dir.glob("rank=*")}
    rows, offsets = {}, {}
    for rank in sorted(ranks):
        written: Counter = Counter()
        for path in local.get(rank, []):
            for record in _lines(path):
                if not is_scalar_record(record):
                    written[(int(record.get("attempt", 0)), int(record["step"]))] += 1
            try:
                acked = read_offset(offset_path(path))
            except Exception:  # noqa: BLE001
                acked = None
            offsets[f"{path.parts[2]}/{rank}"] = {"size": path.stat().st_size, "acked": acked}
        stored: Counter = Counter()
        for part in sorted((run_dir / f"rank={rank}").glob("attempt=*/part-*.parquet")):
            table = pq.ParquetFile(part).read(columns=["attempt", "step"]).to_pydict()  # no partition columns
            for attempt, step in zip(table["attempt"], table["step"]):
                stored[(int(attempt), int(step))] += 1
        missing = [k for k in written if k not in stored]
        extra = [k for k in stored if k not in written]
        rows[str(rank)] = {"local": sum(written.values()), "store": sum(stored.values()), "missing": len(missing),
                           "extra": len(extra), "doubled": sum(1 for v in stored.values() if v > 1),
                           "local_doubled": sum(1 for v in written.values() if v > 1),
                           "first_missing": sorted(missing)[:5], "first_extra": sorted(extra)[:5],
                           "attempts": sorted({a for a, _ in written} | {a for a, _ in stored})}
    return rows, offsets


def _attempt_order_across(local: dict[int, list[Path]]) -> dict:
    """How the hosts' files alone order the attempts of a rank held in more than one file (each attempt's first
    `ts`, each host's own clock), beside the store's order (attempts.json, the server's order of first claims)."""
    from tensorquill import evidence as ev

    for rank, paths in local.items():
        if len(paths) < 2:
            continue
        files = [_lines(p) for p in paths]
        report = ev.attempt_order_report(files, [str(p.parts[2]) for p in paths])
        info = next(iter(report.values()))
        firsts = {}
        for path, records in zip(paths, files):
            for record in records:
                firsts.setdefault(record.get("attempt"), {"host": path.parts[2], "ts": record.get("ts")})
        # What a reader of the files alone keeps (resolve_attempts_across) against the store's order.
        from tensorquill.identity import is_scalar_record

        by_files = [r for r in ev.resolve_attempts_across([[r for r in f if not is_scalar_record(r)] for f in files])]
        run_dir = Path("/store") / "runs" / files[0][0]["run_id"]
        by_store = ev.resolve_attempts([r for r in _rank_records(rank, paths, run_dir) if not is_scalar_record(r)])
        return {"rank": rank, "order": info.get("order"), "how": info.get("attempt_order"), "firsts": firsts,
                "files_last_step": max(r["step"] for r in by_files), "files_records": len(by_files),
                "store_last_step": max(r["step"] for r in by_store), "store_records": len(by_store)}
    return {}


def _differences(want, got, path: str) -> list[str]:
    """Where two JSON values differ (as sdk/tests/_records.py's `differences`): numbers to 1e-12, a value that
    is not finite on the first side against null on the second."""
    import math

    if (isinstance(want, float) and not math.isfinite(want)) or (isinstance(want, str) and want in ("nan", "inf", "-inf")):
        return [] if got is None else [f"{path}: {want!r} != {got!r}"]
    if isinstance(want, bool) or isinstance(got, bool):
        return [] if want is got else [f"{path}: {want!r} != {got!r}"]
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        same = want == got if isinstance(want, int) and isinstance(got, int) else math.isclose(want, got, rel_tol=1e-12)
        return [] if same else [f"{path}: {want!r} != {got!r}"]
    if isinstance(want, dict) and isinstance(got, dict):
        out = [f"{path}: keys differ by {sorted(set(want) ^ set(got))}"] if set(want) != set(got) else []
        return out + [d for key in set(want) & set(got) for d in _differences(want[key], got[key], f"{path}.{key}")]
    if isinstance(want, (list, tuple)) and isinstance(got, list):
        if len(want) != len(got):
            return [f"{path}: {len(want)} items != {len(got)}"]
        return [d for i, (a, b) in enumerate(zip(want, got)) for d in _differences(a, b, f"{path}[{i}]")]
    return [] if want == got else [f"{path}: {want!r} != {got!r}"]


def _nulled(value):
    if isinstance(value, str) and value in ("nan", "inf", "-inf"):
        return None
    if isinstance(value, dict):
        return {key: _nulled(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_nulled(item) for item in value]
    return value


# What a store reader shows of one rank, and what build_evidence gives that a report does not carry: as
# sdk/tests/test_judge_report.py (SHOWN, NOT_CARRIED), which this comparison follows with
# sdk/tests/test_judge_worker.py (_rank_differences, _expected_cross).
SHOWN_EXTRA = ("incidents", "kind_checks", "not_checked", "run_state", "skipped_updates", "checkpoint_tensors",
               "head_trends", "moe_source", "run_id", "rank", "overload_threshold", "starve_window", "starve_ratio",
               "watchdog", "run")


def _rank_records(rank: int, paths: list[Path], run_dir: Path) -> list[dict] | Path:
    """A rank's records as one list in the store's attempt order (attempts.json), or its one file."""
    from tensorquill import evidence as ev

    if len(paths) == 1:
        return paths[0]
    order = ev.stored_attempt_order(run_dir / f"rank={rank}")[0] or []
    records = [r for p in paths for r in _lines(p)]
    place = {a: i for i, a in enumerate(order)}
    return sorted(records, key=lambda r: place.get(r.get("attempt"), len(place)))  # stable within an attempt


def _evidence_compare(run_dir: Path, local: dict[int, list[Path]], status) -> dict:
    import tensorquill
    from tensorquill import activation_compare as ac
    from tensorquill import evidence as ev
    from tensorquill.data_checks import _hashed_steps, _ranks_compared, detect_duplicate_batches
    from tensorquill.identity import is_scalar_record

    shown = SHOWN_EXTRA + tuple(ev.MEASUREMENT_BLOCKS)
    found: list[str] = []
    compared = 0
    kinds: dict = {}
    per_rank = {}
    status = ev.read_watchdog(run_dir / "watchdog.json")
    for rank, paths in sorted(local.items()):
        folder = run_dir / f"rank={rank}"
        look = ev.read_server_report(folder)
        if look["state"] != "current":
            found.append(f"rank {rank}: report {look['state']}: {look['reason']}")
            continue
        got = ev._report_evidence(folder, look, status)
        source = _rank_records(rank, paths, run_dir)
        want = tensorquill.build_evidence(source, watchdog=status)
        per_rank[rank] = tensorquill.build_evidence(source, watchdog=status)
        # The rank's last step, which the all-ranks view takes from a report and a caller gives for evidence
        # judged from records (combine_rank_evidence): the newest attempt's highest step that counts.
        kept = ev.resolve_attempts([r for r in (source if isinstance(source, list) else _lines(source))
                                    if not is_scalar_record(r)])
        per_rank[rank]["last_step"] = max(r["step"] for r in kept if r.get("attempt") == kept[-1].get("attempt"))
        for incident in want["incidents"]:
            if incident["kind"] in ev._STATUS_INCIDENT_KINDS:
                incident.pop("scalars", None)
        if isinstance(got.get("watchdog"), dict):
            dropped = ev._rank_dropped_rows_said(status, rank)
            got["watchdog"] = {k: v for k, v in got["watchdog"].items() if k not in dropped}
        for key in shown:
            if (key in want) != (key in got):
                found.append(f"rank {rank} {key}: in build_evidence {key in want}, read back {key in got}")
            elif key in want:
                if want[key] is None and got[key] is None:
                    continue  # nothing on either side: not a comparison
                compared += 1
                found += _differences(ev.json_safe(want[key]), _nulled(got[key]), f"rank {rank} {key}")
        kinds[rank] = sorted({i["kind"] for i in want["incidents"]})
    # The all-ranks view of the store (reports and status) against the same view of the files' evidence.
    view = ev.all_ranks_evidence(run_dir)
    combined = ev.combine_rank_evidence(per_rank, status=status, status_expected=True)
    # Each value is expected on both sides: one missing is a difference, not a match of two nulls.
    for name, want_value, got_value in (
            ("kind_checks", combined.get("kind_checks"), view.get("kind_checks")),
            ("run_state", (combined.get("run_state") or {}).get("state"), (view.get("run_state") or {}).get("state")),
            ("judged_ranks", sorted(local), view.get("judged_ranks"))):
        if not want_value or not got_value:
            found.append(f"all ranks {name}: no value (from the files {want_value!r}, from the store {got_value!r})")
            continue
        compared += 1
        found += _differences(want_value, got_value, f"all ranks {name}")
    # The cross-rank object in the status against the Python functions on every host's files.
    records = [r for rank, paths in sorted(local.items()) for r in
               (tensorquill.load_records(paths[0], all_attempts=True) if len(paths) == 1
                else [x for x in _rank_records(rank, paths, run_dir) if not is_scalar_record(x)])]
    resolved = ev.resolve_attempts([r for r in records if not is_scalar_record(r)])
    duplicates = detect_duplicate_batches(resolved)
    replica = ev.replica_across_ranks(records) or ev._replica_object(ev.compare_replicas(records), ev.DRIFT_TOLERANCE)
    probe = ev.activation_across_ranks(records)
    if probe is not None and ac.asked(probe):
        replica = {**replica, "probe": ac.status_section(probe)}
    expected = {"duplicate_batches": {k: v for k, v in duplicates.items() if k != "kind"} if duplicates else None,
                "ranks_compared": _ranks_compared(_hashed_steps(resolved)), "replica": replica}
    if isinstance(expected["replica"], dict) and "legacy" in expected["replica"]:
        expected["replica"]["legacy"] = sorted(expected["replica"]["legacy"], key=lambda e: (e["step"], e["rank"]))
    raw = _read_json(run_dir / "watchdog.json") or {}
    stated = {key: raw.get(key) for key in expected}
    if isinstance(stated["replica"], dict):
        for key in ("covers", "made_with", "waiting"):
            stated["replica"].pop(key, None)
    # ranks_compared and replica are expected in every run here (each rank hashes its batches and the judge
    # always writes the cross-rank object); duplicate_batches only where a batch was drawn twice, and its
    # absence on both sides is no comparison.
    not_compared = []
    for key, want_value in expected.items():
        if want_value is None and key == "duplicate_batches":
            if stated[key] is not None:
                found.append(f"watchdog.json.{key}: none expected, the status has {stated[key]!r}")
            not_compared.append(key)
            continue
        if want_value is None or stated[key] is None:
            found.append(f"watchdog.json.{key}: no value (from the files {want_value!r}, in the status {stated[key]!r})")
            continue
        compared += 1
        found += _differences(want_value, stated[key], f"watchdog.json.{key}")
    return {"differences": found, "compared": compared, "not_compared": not_compared, "kinds": kinds,
            "run_state": view["run_state"]["state"], "view_reasons": (view["run_state"] or {}).get("reasons"),
            "files_reasons": (combined["run_state"] or {}).get("reasons")}


INSIDE = {"_rank-host": rank_host_main, "_check": check_main, "_done": done_main, "_procs": procs_main,
          "_reports": reports_main}


if __name__ == "__main__":
    sys.exit(main())
