"""Faults found in an independent review of `python -m tensorquill send` and of init's fall back output folder at
8118db3b (Dec 5, 2026). Each test fails at that commit, through a real server process or a real child process.

- A store that keeps its store ID (store.json) but no longer holds the run (runs/ deleted): the offset file's saved
  offset passes the store check, so the command says "already sent" and exits 0 while the store holds nothing.
- A server that takes the TCP connection and never answers, with a --timeout shorter than gRPC's own wait for the
  server's first HTTP/2 frame (about 20 s here): no error is raised in time, so it is not read as unreachable, and
  every file waits its whole --timeout (the README says a server that is down costs one timeout). With --timeout 45
  gRPC's UNAVAILABLE comes first and the later files are "not tried", as they should be.
- Ctrl-C during a send ends the command with a KeyboardInterrupt traceback and no summary line.
- A working folder that was deleted under the job: init raises FileNotFoundError into the training script.
Tests only.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from test_send_command import BINARY, SENDER_ENV, SRC, Server, by_hand, send, stored_steps

pytest.importorskip("pyarrow.flight")
pytestmark = pytest.mark.skipif(BINARY is None, reason="tensorquill-server is not built")


def test_a_store_that_lost_the_run_is_not_said_already_sent(tmp_path):
    out = tmp_path / "out"
    by_hand(out / "lost.rank0.jsonl", "lost", 0, range(20))
    store = tmp_path / "store"
    server = Server(store)
    try:
        first = send(tmp_path, str(out), "--endpoint", server.endpoint)
    finally:
        assert server.terminate() == 0
    assert first.returncode == 0, first.stdout + first.stderr
    assert stored_steps(store, "lost", 0) == list(range(20))
    # The run is removed from the store; store.json (the store ID) stays, as when a run is deleted to be sent again
    # or a retention rule removes old runs.
    shutil.rmtree(store / "runs")
    server = Server(store)
    try:
        again = send(tmp_path, str(out), "--endpoint", server.endpoint)
        time.sleep(0.6)  # past the server's flush interval
        held = stored_steps(store, "lost", 0)
    finally:
        assert server.terminate() == 0
    # Exit 0 is "the server confirmed every file whole": then the store must hold the file's steps.
    assert again.returncode != 0 or held == list(range(20)), (again.stdout, held)


def test_a_server_that_never_answers_costs_one_timeout_not_one_a_file(tmp_path):
    out = tmp_path / "out"
    for rank in range(3):
        by_hand(out / f"mute.rank{rank}.jsonl", "mute", rank, range(5))
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(16)  # takes the connection, never speaks HTTP/2
    try:
        started = time.monotonic()
        done = send(tmp_path, str(out), "--endpoint", f"grpc://127.0.0.1:{listener.getsockname()[1]}",
                    "--timeout", "2")
        took = time.monotonic() - started
    finally:
        listener.close()
    assert done.returncode == 1
    later = [line for line in done.stdout.splitlines() if "mute.rank1" in line or "mute.rank2" in line]
    assert len(later) == 2 and all("not tried" in line for line in later), (took, done.stdout)


def test_ctrl_c_ends_a_send_without_a_traceback(tmp_path):
    folder = tmp_path / "big"
    folder.mkdir()
    with open(folder / "big.rank0.jsonl", "w", encoding="utf-8") as file:
        for step in range(150_000):
            file.write(json.dumps({"schema_version": 1, "run_id": "big", "rank": 0, "step": step, "ts": 1.0,
                                   "grad_norm": 0.5, "loss": 1.0}) + "\n")
    server = Server(tmp_path / "store")
    try:
        env = {k: v for k, v in os.environ.items() if k not in SENDER_ENV}
        env["PYTHONPATH"] = os.pathsep.join([str(SRC), *filter(None, [os.environ.get("PYTHONPATH")])])
        child = subprocess.Popen([sys.executable, "-m", "tensorquill", "send", str(folder), "--endpoint",
                                  server.endpoint], cwd=tmp_path, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True)
        deadline = time.monotonic() + 60
        while not (folder / "big.rank0.offset").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert child.poll() is None, "the send ended before it could be interrupted"
        child.send_signal(signal.SIGINT)
        out, err = child.communicate(timeout=120)
    finally:
        assert server.terminate() == 0
    assert child.returncode != 0
    assert "Traceback" not in err, err[-2000:]


def test_a_deleted_working_folder_does_not_raise_into_training(tmp_path):
    script = textwrap.dedent("""
        import os, sys, torch, tensorquill
        os.rmdir(os.getcwd())
        model = torch.nn.Linear(4, 1)
        session = tensorquill.init(model, run_id="gone", every=2, endpoint=None)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        for _ in range(4):
            optimizer.zero_grad()
            model(torch.randn(2, 4)).sum().backward()
            optimizer.step()
        session.close()
        print("TRAINED")
    """)
    work = tmp_path / "work"
    work.mkdir()
    temporary = tmp_path / "tmp"
    temporary.mkdir(mode=0o700)
    env = {k: v for k, v in os.environ.items() if k not in SENDER_ENV}
    env["PYTHONPATH"] = os.pathsep.join([str(SRC), *filter(None, [os.environ.get("PYTHONPATH")])])
    env["TMPDIR"] = str(temporary)
    done = subprocess.run([sys.executable, "-c", script], cwd=work, env=env, capture_output=True, text=True,
                          timeout=300)
    assert done.returncode == 0 and "TRAINED" in done.stdout, done.stderr[-2000:]
