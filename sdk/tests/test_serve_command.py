"""`python -m tensorquill serve` as a command (one-engine contract J1): the server's lines passed through as
they are, its exit status on SIGTERM and SIGINT, what it refuses before it starts anything (a store that is not on
local disk, thresholds the detectors refuse, no binary, a binary of another protocol, no pyarrow), the flags it adds,
takes as given or keeps for itself, and the thresholds it judges by. The tests that start a server are skipped without
the binary or pyarrow; the refusals need neither (a stand-in script answers `protocol` where one is needed).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import judge as jd

from _judge_harness import (BINARY, DUMP_STACKS, HAS_BINARY, HAS_PYARROW, SDK, Served, alive, judged, process_table,
                            processes, serve_env, stack_dump)


def needs_server(test):
    """Skipped, one by one, without pyarrow or the binary."""
    test = pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed")(test)
    return pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")(test)


def _records(folder: Path, steps: int = 30, run: str = "cmd") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{run}.rank0.jsonl").open("w", encoding="utf-8") as out:
        for step in range(steps):
            out.write(json.dumps({"schema_version": 1, "run_id": run, "rank": 0, "attempt": 1, "step": step,
                                  "ts": float(step), "grad_norm": 1.0 + 0.01 * (step % 5), "loss": 1.0}) + "\n")
    return folder


def _own(stderr: str) -> list[str]:
    """The command's own lines: torch, which the package imports, may warn on standard error first (with no NumPy,
    as in some CI jobs)."""
    return [line for line in stderr.splitlines() if line.startswith("python -m tensorquill serve:")]


def _serve(tmp_path: Path, *argv: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "tensorquill", "serve", *argv], capture_output=True, text=True,
                          timeout=120, env=serve_env(tmp_path, **env), cwd=SDK)


def _stand_in(path: Path, protocol_lines: str) -> Path:
    """A program that answers `protocol` with `protocol_lines` (shell) and fails at anything else: `serve` asks
    the binary its protocol before anything else, so nothing more of it is run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\nif [ "$1" = protocol ]; then\n{protocol_lines}\nfi\ntouch "$0.ran"\nexit 3\n',
                    encoding="utf-8")
    path.chmod(0o755)
    return path


def test_a_store_that_is_not_on_local_disk_is_refused_before_anything_starts(tmp_path):
    done = _serve(tmp_path, "--store", "s3://bucket/prefix", "--listen", "127.0.0.1:0")
    assert done.returncode == 2
    assert done.stdout == ""
    assert _own(done.stderr) == [
        "python -m tensorquill serve: the judge reads a store on local disk in this version, and s3://bucket/prefix"
        " is not one (cloud stores are judged from 0.2.0)"]


def test_thresholds_the_detectors_refuse_are_refused_before_anything_starts(tmp_path):
    done = _serve(tmp_path, "--store", str(tmp_path / "store"), "--thresholds", '{"starve_window": 0}')
    assert done.returncode == 2 and done.stdout == ""
    assert "--thresholds: the detectors refuse these thresholds: starve_window must be at least 1" in done.stderr
    done = _serve(tmp_path, "--store", str(tmp_path / "store"), "--thresholds", '{"spike": 3}')
    assert done.returncode == 2 and "--thresholds: unknown thresholds: spike" in done.stderr
    done = _serve(tmp_path, "--store", str(tmp_path / "store"), "--judge-interval", "0")
    assert done.returncode == 2 and "--judge-interval must be a number of seconds above 0" in done.stderr


def test_without_the_binary_it_says_so_and_starts_nothing(tmp_path):
    done = _serve(tmp_path, "--store", str(tmp_path / "store"), TENSORQUILL_SERVER_BIN=str(tmp_path / "nowhere"))
    assert done.returncode == 2 and done.stdout == ""
    [said] = _own(done.stderr)
    assert said.startswith("python -m tensorquill serve: tensorquill-server was not found (")


def test_without_pyarrow_it_names_the_extra_and_starts_nothing(tmp_path):
    """pyarrow hidden from the command by a `sitecustomize` ahead of everything on its path; the binary named is a
    stand-in that reports this SDK's protocol, since `serve` asks that first, and is never started."""
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    (hidden / "sitecustomize.py").write_text(
        "import sys\nfor name in ('pyarrow', 'pyarrow.parquet', 'pyarrow.flight'):\n    sys.modules[name] = None\n")
    binary = _stand_in(tmp_path / "bin" / "tensorquill-server", f"echo {jd.PROTOCOL}; exit 0")
    env = serve_env(tmp_path, TENSORQUILL_SERVER_BIN=str(binary))
    env["PYTHONPATH"] = os.pathsep.join([str(hidden), env["PYTHONPATH"]])
    done = subprocess.run([sys.executable, "-m", "tensorquill", "serve", "--store", str(tmp_path / "store")],
                          capture_output=True, text=True, timeout=60, env=env, cwd=SDK)
    assert done.returncode == 2 and done.stdout == ""
    assert _own(done.stderr) == [
        "python -m tensorquill serve: the judge reads the server's Parquet parts with pyarrow, which is not installed:"
        " pip install 'tensorquill[flight]'"]
    assert not (tmp_path / "bin" / "tensorquill-server.ran").exists()


@pytest.mark.skipif(os.name == "nt", reason="the stand-in binaries are shell scripts")
@pytest.mark.parametrize("answer", ["older", "oldest", "newer", "none"])
def test_a_binary_of_another_protocol_or_of_none_is_refused_before_anything_starts(tmp_path, answer):
    """`serve` asks the binary its protocol first and refuses any number but `PROTOCOL` (7 since the server's class
    table grew to 35 kinds; a binary of 6, the number before, is refused too) with one line naming both numbers, or a binary that reports none with one line saying so; the
    binary is run for nothing else, and nothing is written."""
    lines = {"older": "echo 6; exit 0", "oldest": "echo 5; exit 0", "newer": f"echo {jd.PROTOCOL + 1}; exit 0",
             "none": "echo \"error: unrecognized subcommand 'protocol'\" >&2; exit 2"}[answer]
    binary = _stand_in(tmp_path / "bin" / "tensorquill-server", lines)
    done = _serve(tmp_path, "--store", str(tmp_path / "store"), TENSORQUILL_SERVER_BIN=str(binary))
    assert done.returncode == 2 and done.stdout == ""
    [said] = _own(done.stderr)
    assert "Traceback" not in done.stderr
    if answer == "none":
        assert "does not report a protocol number" in said and f"needs protocol {jd.PROTOCOL}" in said
        assert jd.INSTALL_HINT in said
    else:
        spoken = {"older": 6, "oldest": 5}.get(answer, jd.PROTOCOL + 1)
        assert f"{binary} speaks protocol {spoken} and this tensorquill needs protocol {jd.PROTOCOL}" in said
    assert not (tmp_path / "bin" / "tensorquill-server.ran").exists() and not (tmp_path / "store").exists()


def test_the_servers_command_line_keeps_thresholds_for_the_judge_and_adds_no_no_detect():
    """`--thresholds` is the judge's, in either form, and is not passed to the server; `--no-detect` is not added
    (a server of protocol 6 has no detectors), and one given is passed on once."""
    for given in (["--thresholds", '{"starve_window": 7}'], ['--thresholds={"starve_window": 7}']):
        command = jd.server_command("/bin/tq", ["--store", "/s", *given, "--listen", "127.0.0.1:0"], 42)
        assert command == ["/bin/tq", "--store", "/s", "--listen", "127.0.0.1:0", "--exit-with-parent=42",
                           "--http-listen", jd.DEFAULT_HTTP]
    command = jd.server_command("/bin/tq", ["--store", "/s", "--no-detect", "--http-listen", "127.0.0.1:0"], 42)
    assert command == ["/bin/tq", "--store", "/s", "--no-detect", "--http-listen", "127.0.0.1:0",
                       "--exit-with-parent=42", "--listen", "127.0.0.1:50051"]
    assert command.count("--no-detect") == 1


def test_a_store_alone_is_served_with_the_default_flight_listener():
    """Until Dec 6, 2026 `serve --store S` gave the server --http-listen without --listen, which the server reads as a
    viewer, and the judge's token then stopped it at its start (AUDIT.md B-4). Neither --listen nor --records: the
    listener the senders' token is made for (127.0.0.1:50051) is given."""
    for given in ([], ["--ui"], ["--http-listen", "127.0.0.1:0"]):
        command = jd.server_command("/bin/tq", ["--store", "/s", *given], 42)
        assert command[command.index("--listen") + 1] == "127.0.0.1:50051", command
    assert "--listen" not in jd.server_command("/bin/tq", ["--records", "/r"], 42)
    assert jd.server_command("/bin/tq", ["--store", "/s", "--listen=127.0.0.1:0"], 42).count("--listen") == 0


def test_the_store_is_read_from_a_url_or_a_path():
    assert jd.local_store("file:///var/lib/tq%20store") == Path("/var/lib/tq store")
    assert jd.local_store("relative/store") == Path("relative/store")
    assert jd.local_store("gs://bucket/x") is None and jd.local_store("S3://bucket") is None


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
@needs_server
def test_the_servers_lines_pass_through_and_a_stop_signal_stops_it_with_its_status(tmp_path, sig):
    served = Served(tmp_path, _records(tmp_path / "records"), tmp_path / "store")
    served.wait_for(lambda: judged(served.store, "cmd", {0: 29}), "the rank judged")
    server = served.server_pid
    code = served.stop(sig)
    assert code == 0, served.said()
    assert served.out[0] == f"tensorquill-server http on {served.address}"
    assert served.out[1] == f"http://{served.address}"
    assert len(served.out) == 2, served.said()
    assert f"tensorquill-server: records {tmp_path / 'records'}, store {tmp_path / 'store'}" in served.err
    assert "tensorquill-server: the judge's intake is on (PUT /v1/judge/...; TENSORQUILL_JUDGE_TOKEN given)" in served.err
    assert not any(line.startswith(("python -m tensorquill serve:", "tensorquill judge:")) for line in served.err), \
        served.said()
    assert not alive(server)  # the server is gone


_HELD = DUMP_STACKS + '''
import os, signal, sys, threading, types
from tensorquill import judge as jd

armed, fired = [], []
real_status = jd._status


def status(address):
    armed.append(True)
    return real_status(address)


class Held(threading.Event):
    def wait(self, timeout=None):
        if armed and not fired and threading.current_thread() is threading.main_thread():
            fired.append(True)
            with self._cond:
                os.write(2, b"SIGTERM sent with the lock held\\n")
                os.kill(os.getpid(), signal.SIGTERM)
                for _ in range(100000):  # Python steps with the lock held: the handler runs among them
                    pass
        return super().wait(timeout)


jd._status = status
jd.threading = types.SimpleNamespace(**{**vars(threading), "Event": Held})
sys.exit(jd.serve_main(sys.argv[1:]))
'''


@needs_server
def test_a_stop_signal_that_lands_while_the_command_waits_on_its_stop_event_stops_it(tmp_path):
    """A SIGTERM handled while the main thread holds the lock inside `stop.wait()` (Python runs a handler between
    two steps of the main thread, wherever they are). The handler took that Event's lock and waited for it forever,
    so the command never passed the signal on and never ended; it now takes no lock. Made certain here by an Event
    whose `wait` sends the signal itself with its lock held, once the server has started."""
    script = tmp_path / "held.py"
    script.write_text(_HELD)
    done = subprocess.Popen([sys.executable, str(script), "--records", str(_records(tmp_path / "records")), "--store",
                             str(tmp_path / "store"), "--http-listen", "127.0.0.1:0", "--flush-seconds", "0.2"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=serve_env(tmp_path), cwd=SDK)
    try:
        out, err = done.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        server = [pid for pid, parent, _, command in processes() if parent == done.pid and "tensorquill-server" in command]
        stack_dump(done)  # each thread's stack to stderr, then SIGKILL; its server follows
        out, err = done.communicate()
        raise AssertionError(f"the command did not end within 60 s of a SIGTERM (its server {server})\n{err}")
    assert "SIGTERM sent with the lock held" in err, err
    assert done.returncode == 0, out + err
    assert out.splitlines()[0].startswith("tensorquill-server http on "), out
    assert _servers_on(tmp_path / "store") == []


@pytest.mark.parametrize("given", ["no-detect", "token"])
@needs_server
def test_a_no_detect_or_a_token_given_by_the_user_is_taken_or_replaced(tmp_path, given):
    """`--no-detect` given is what the command gives, and is not given twice (the server refuses a flag given twice);
    a `TENSORQUILL_JUDGE_TOKEN` of the caller's is not used, and said so: the server gets a fresh one."""
    extra = ("--no-detect",) if given == "no-detect" else ()
    env = {"TENSORQUILL_JUDGE_TOKEN": "x" * 40} if given == "token" else {}
    served = Served(tmp_path, _records(tmp_path / "records"), tmp_path / "store", *extra, env=env)
    try:
        served.wait_for(lambda: judged(served.store, "cmd", {0: 29}), "the rank judged")
        said = [line for line in served.err if line.startswith("python -m tensorquill serve:")]
        if given == "token":
            assert said == ["python -m tensorquill serve: TENSORQUILL_JUDGE_TOKEN is set in this environment and is"
                            " not used: the server gets a fresh token of its own"]
        else:
            assert said == []
    finally:
        assert served.stop() == 0, served.said()


@needs_server
def test_thresholds_given_are_judged_by_and_listed_in_the_report(tmp_path):
    served = Served(tmp_path, _records(tmp_path / "records"), tmp_path / "store", "--thresholds",
                    '{"starve_window": 7, "update_window": 9}')
    try:
        served.wait_for(lambda: ev.read_server_report(served.store / "runs" / "cmd" / "rank=0",
                                                      starve_window=7, update_window=9)["state"] == "current",
                        "the rank judged with the thresholds given")
        report = json.loads((served.store / "runs" / "cmd" / "rank=0" / "incidents.json").read_text())
        assert (report["thresholds"]["starve_window"], report["thresholds"]["update_window"]) == (7, 9)
        assert report["kind_checks"]["update_spike"]["records_needed"] == \
            ev.build_evidence(tmp_path / "records" / "cmd.rank0.jsonl", update_window=9)["kind_checks"]["update_spike"]["records_needed"]
    finally:
        assert served.stop() == 0, served.said()


@needs_server
def test_a_server_that_refuses_its_flags_ends_the_command_with_its_status_and_its_line(tmp_path):
    done = _serve(tmp_path, "--records", str(_records(tmp_path / "records")), "--no-such-flag")
    assert done.returncode == 2, done.stdout + done.stderr
    assert "unexpected argument '--no-such-flag'" in done.stderr
    assert _own(done.stderr) == ["python -m tensorquill serve: tensorquill-server stopped at its start (exit status 2)"]


def _servers_on(store: Path) -> list[str]:
    """Each running server on `store`, as its pid and command line."""
    return [f"{pid} {command}" for pid, _, state, command in processes()
            if "tensorquill-server" in command and str(store) in command and not state.startswith("Z")]


def test_the_process_table_is_read_from_proc_as_linux_writes_it(tmp_path):
    """The harness finds a serve command's server from /proc on Linux (`ps` elsewhere); this reads a /proc folder
    made here, so that the Linux reading is checked on every machine: a parent's pid read after the last ")" of
    `stat` (a process name may hold one), the command line's NUL-separated words, and a process that ended while
    the folder was listed left out."""
    from _judge_harness import read_proc

    def made(pid: int, name: str, state: str, parent: int, words: list[str]) -> None:
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "stat").write_text(f"{pid} ({name}) {state} {parent} {pid} {pid} 0 -1 4194560 0\n")
        (tmp_path / str(pid) / "cmdline").write_bytes(b"".join(word.encode() + b"\0" for word in words))

    made(10, "python3.12", "S", 1, ["/usr/bin/python3", "-m", "tensorquill", "serve"])
    made(11, "tensorquill-ser", "S", 10, ["/home/runner/work/a/a/server/target/debug/tensorquill-server", "--store", "s"])
    made(12, "a) name (b", "Z", 10, [])
    (tmp_path / "13").mkdir()  # ended while listed
    (tmp_path / "self").mkdir()
    assert sorted(read_proc(tmp_path)) == [
        (10, 1, "S", "/usr/bin/python3 -m tensorquill serve"),
        (11, 10, "S", "/home/runner/work/a/a/server/target/debug/tensorquill-server --store s"),
        (12, 10, "Z", ""),
    ]


@needs_server
def test_a_sigkill_of_the_command_at_any_moment_leaves_no_server_and_a_free_store(tmp_path):
    """The server is started with --exit-with-parent=<the command's pid>, so a SIGKILL of the command
    (which it cannot catch) at ten moments leaves no server 3 s later, and the next server takes the store at once
    (its lock is free). Five moments are from the command's start, before or while it starts the server; five are
    after the server's start line, while it serves, so that the test bites on a slow machine too."""
    import random
    import threading

    chosen = random.Random(20261130)
    records = _records(tmp_path / "records", steps=200)
    store = tmp_path / "store"
    plan = [("start", round(chosen.uniform(0.0, 2.0), 2)) for _ in range(5)] + \
        [("serving", round(chosen.uniform(0.0, 1.0), 2)) for _ in range(5)]
    serving = 0
    try:
        for when, delay in plan:
            command = subprocess.Popen(
                [sys.executable, "-m", "tensorquill", "serve", "--records", str(records), "--store", str(store),
                 "--http-listen", "127.0.0.1:0", "--flush-seconds", "0.2"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=serve_env(tmp_path), cwd=SDK)
            started = threading.Event()

            def watch(stream=command.stdout, started=started):
                for line in iter(stream.readline, ""):
                    if line.startswith("tensorquill-server http on "):
                        started.set()

            threading.Thread(target=watch, daemon=True).start()
            if when == "serving":
                assert started.wait(60), "the command did not start its server"
                # The lookup below finds a running server: without this, a lookup that found none would pass.
                assert len(_servers_on(store)) == 1, process_table(command.pid)
            time.sleep(delay)
            if started.is_set():
                serving += 1
            command.send_signal(signal.SIGKILL)
            command.wait(30)
            command.stdout.close()
            deadline = time.monotonic() + 3.0
            while _servers_on(store) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert _servers_on(store) == [], f"a server outlived its command killed at {when} + {delay} s"
            if not (store / "store.json").exists():
                continue  # killed before the server made the store
            server = subprocess.Popen([os.environ.get("TENSORQUILL_SERVER_BIN") or str(BINARY), "--listen",
                                       "127.0.0.1:0", "--store", str(store), "--catalog", "off"],
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                      env=serve_env(tmp_path))
            try:
                began = time.monotonic()
                line = server.stdout.readline()
                assert line.startswith("tensorquill-server listening on "), (when, delay, line)
                assert time.monotonic() - began < 5, f"the store's lock was held after a kill at {when} + {delay} s"
            finally:
                server.terminate()
                server.wait(30)
                server.stdout.close()
        assert serving >= 5, serving
    finally:
        for line in _servers_on(store):  # none is expected: a server left by a failure is not left running
            os.kill(int(line.split()[0]), signal.SIGKILL)


def test_help_says_what_serve_adds_then_the_servers_own_flags(tmp_path):
    done = _serve(tmp_path, "--help")
    assert done.returncode == 0
    assert done.stdout.startswith("usage: python -m tensorquill serve [--judge-interval SECONDS]")
    # --thresholds is serve's own (the judge applies it), named before the server's flags.
    own, _, servers = done.stdout.partition("The server's own flags follow")
    assert "--thresholds JSON" in own and "not passed to the server" in own
    if HAS_BINARY:
        assert "--http-listen" in servers
