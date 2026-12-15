"""`python -m tensorquill send`: a finished run's records files sent to a server afterwards, as a person does from a
cluster's login node once a job whose compute nodes had no outbound network has ended (lane L, Dec 4, 2026).

Every test runs the command as a child process against the real `tensorquill-server`, and reads what it printed, its
exit code and the store it filled. Needs the server binary (`cargo build --manifest-path server/Cargo.toml`) and
pyarrow; skipped without them. The usage errors and the run without pyarrow are in test_send_command_usage.py, which
needs neither.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

import conftest

pytest.importorskip("pyarrow.flight")
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

import tensorquill  # noqa: E402
from tensorquill.flight import row_to_record  # noqa: E402
from tensorquill.sink import write_end_marker  # noqa: E402


def _server_binary() -> Path | None:
    named = os.environ.get(conftest.SERVER_BIN_ENV)
    return Path(named) if named else conftest.built_server_binary()


BINARY = _server_binary()
pytestmark = pytest.mark.skipif(BINARY is None, reason="tensorquill-server is not built")

SRC = Path(tensorquill.__file__).resolve().parents[1]
SENDER_ENV = ("TENSORQUILL_ENDPOINT", "TENSORQUILL_TOKEN", "TENSORQUILL_TLS_CA")


class Server:
    def __init__(self, store: Path, *extra: str, token: str | None = None) -> None:
        env = {k: v for k, v in os.environ.items() if k not in SENDER_ENV}
        if token is not None:
            env["TENSORQUILL_TOKEN"] = token
        self.process = subprocess.Popen(
            [str(BINARY), "--listen", "127.0.0.1:0", "--store", str(store), "--flush-seconds", "0.2",
             "--watchdog-seconds", "0.2", *extra],
            stdout=subprocess.PIPE, text=True, env=env,
        )
        line = self.process.stdout.readline()  # "tensorquill-server listening on 127.0.0.1:PORT"
        self.endpoint = f"grpc://127.0.0.1:{int(line.rsplit(':', 1)[1])}"

    def terminate(self) -> int:
        self.process.send_signal(signal.SIGTERM)
        code = self.process.wait(20)
        self.process.stdout.close()
        return code


def send(cwd: Path, *args: str, timeout: float = 120, token: str | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in SENDER_ENV}
    if token is not None:
        env["TENSORQUILL_TOKEN"] = token
    env["PYTHONPATH"] = os.pathsep.join([str(SRC), *filter(None, [os.environ.get("PYTHONPATH")])])
    return subprocess.run([sys.executable, "-m", "tensorquill", "send", *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=timeout)


def stored_steps(store: Path, run_id: str, rank: int) -> list[int]:
    parts = sorted((store / "runs" / run_id / f"rank={rank}").glob("attempt=*/part-*.parquet"))
    rows = [row_to_record(row) for part in parts for row in pq.read_table(part, partitioning=None).to_pylist()]
    return sorted(r["step"] for r in rows)


def parts_of(store: Path) -> list[str]:
    return sorted(str(p.relative_to(store)) for p in (store / "runs").rglob("*.parquet"))


def by_hand(path: Path, run_id: str, rank: int, steps: range, *, extra: str = "") -> None:
    """Records as a rank writes them, one JSON line a step, with `extra` appended as written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        for step in steps:
            file.write(json.dumps({"schema_version": 1, "run_id": run_id, "rank": rank, "step": step,
                                   "ts": 1.0, "grad_norm": 0.5}) + "\n")
        file.write(extra)


def captured(tmp_path: Path, run_id: str, steps: int) -> Path:
    """Rank 0 of a run captured by `tensorquill.init` with no endpoint and closed: its records file, its manifest and
    its end marker in tensorquill-out/, as a job on a compute node without a network leaves them."""
    model = torch.nn.Linear(8, 1)
    session = tensorquill.init(model, run_id=run_id, every=5, endpoint=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    for _ in range(steps):
        optimizer.zero_grad()
        model(torch.randn(4, 8)).pow(2).mean().backward()
        optimizer.step()
    session.close()
    return tmp_path / "tensorquill-out" / f"{run_id}.rank0.jsonl"


def wait_for_status(run_dir: Path, ready, seconds: float = 15) -> dict:
    deadline = time.monotonic() + seconds
    status = None
    while time.monotonic() < deadline:
        status = tensorquill.evidence.read_watchdog(run_dir / "watchdog.json")
        if status and ready(status):
            return status
        time.sleep(0.1)
    raise AssertionError(f"timed out; last status {status}")


def lines_of(out: str, name: str) -> list[str]:
    return [line for line in out.splitlines() if name in line]


def test_a_folder_of_two_ranks_is_sent_whole_and_a_second_send_sends_nothing(tmp_path, monkeypatch):
    for name in SENDER_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    rank0 = captured(tmp_path, "later", 30)
    rank1 = tmp_path / "tensorquill-out" / "later.rank1.jsonl"
    by_hand(rank1, "later", 1, range(30))  # no end marker beside it: a rank that does not look finished
    store = tmp_path / "store"
    server = Server(store)
    try:
        first = send(tmp_path, "--endpoint", server.endpoint)  # no path: the default folder, tensorquill-out
        assert first.returncode == 0, first.stdout + first.stderr
        [line0] = lines_of(first.stdout, rank0.name)
        [line1] = lines_of(first.stdout, rank1.name)
        assert "run later, rank 0" in line0 and "sent whole" in line0
        assert "does not look finished" not in line0  # closed by session.close(): its end marker is there
        assert "run later, rank 1" in line1 and "sent whole" in line1 and "does not look finished" in line1
        assert "2 sent whole" in first.stdout.splitlines()[-1]
        assert stored_steps(store, "later", 0) == [r["step"] for r in tensorquill.load_records(rank0)] == list(range(30))
        assert stored_steps(store, "later", 1) == list(range(30))
        # Rank 0's manifest is not sent: the server offers no way, over its Flight endpoint, to see whether it holds one
        # for the run, and a send made later must not replace one a live stream stored. The line says so.
        assert not (store / "runs" / "later" / "run.json").exists()
        assert "manifest" in line0 and "not sent" in line0 and "manifest" not in line1
        # Rank 0's end marker is told to the server as its live sender would have told it at close. (Rank 1, which has
        # none, is sent with its end declared not known, so the server reads it ended without notice: held by
        # test_a_rank_with_no_end_marker below and, branch by branch, by test_send_end_told_or_not.py.)
        status = wait_for_status(store / "runs" / "later", lambda s: any(r["rank"] == 0 and r.get("ended")
                                                                         for r in s["ranks"]))
        assert {r["rank"]: r.get("ended") for r in status["ranks"]}[0] == {"state": "closed", "outcome": "closed"}
        stored = parts_of(store)

        again = send(tmp_path, "tensorquill-out", "--endpoint", server.endpoint)
        assert again.returncode == 0, again.stdout + again.stderr
        assert "not sent again" in lines_of(again.stdout, rank0.name)[0]
        assert "not sent again" in lines_of(again.stdout, rank1.name)[0]
        assert "2 resting on a saved offset" in again.stdout.splitlines()[-1]
        time.sleep(0.5)  # past the server's flush interval: a part written by the second send would be there
        assert parts_of(store) == stored
    finally:
        assert server.terminate() == 0


def test_another_store_is_sent_every_file_from_its_first_byte(tmp_path):
    path = tmp_path / "moved.rank0.jsonl"
    by_hand(path, "moved", 0, range(20))
    empty = tmp_path / "moved.rank1.jsonl"
    empty.write_bytes(b"")  # a rank that wrote nothing
    first = Server(tmp_path / "store-a")
    try:
        done = send(tmp_path, str(tmp_path), "--endpoint", first.endpoint)
    finally:
        assert first.terminate() == 0
    assert done.returncode == 0, done.stdout + done.stderr
    assert "nothing to send: the file is empty" in lines_of(done.stdout, empty.name)[0]
    # The offset file beside the records now says the whole file is confirmed, by store A. Store B has none of it.
    second = Server(tmp_path / "store-b")
    try:
        again = send(tmp_path, str(path), "--endpoint", second.endpoint)
    finally:
        assert second.terminate() == 0
    assert again.returncode == 0, again.stdout + again.stderr
    [line] = lines_of(again.stdout, path.name)
    assert "sent whole" in line and "not sent again" not in line
    assert stored_steps(tmp_path / "store-b", "moved", 0) == list(range(20))


def test_a_file_with_a_line_left_out_is_not_confirmed_and_says_so(tmp_path):
    path = tmp_path / "leftout.rank0.jsonl"
    # A step past Int64: the sender cannot send its key, leaves the line out and counts it (left_out_lines).
    by_hand(path, "leftout", 0, range(10), extra=json.dumps({"schema_version": 1, "run_id": "leftout", "rank": 0,
                                                             "step": 2**63, "ts": 1.0}) + "\n")
    by_hand(path, "leftout", 0, range(10, 20))
    server = Server(tmp_path / "store")
    try:
        done = send(tmp_path, str(path), "--endpoint", server.endpoint)
    finally:
        assert server.terminate() == 0
    assert done.returncode == 1, done.stdout + done.stderr
    [line] = lines_of(done.stdout, path.name)
    assert "not confirmed" in line and "1 line" in line and "left out" in line
    assert "1 not confirmed" in done.stdout.splitlines()[-1]
    assert stored_steps(tmp_path / "store", "leftout", 0) == list(range(20))


def test_no_server_listening_is_exit_1_within_the_timeout(tmp_path):
    path = tmp_path / "nobody.rank0.jsonl"
    by_hand(path, "nobody", 0, range(5))
    other = tmp_path / "nobody.rank1.jsonl"
    by_hand(other, "nobody", 1, range(5))
    with socket.socket() as probe:  # a port nothing listens on once this socket is closed
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    started = time.monotonic()
    done = send(tmp_path, str(tmp_path), "--endpoint", f"grpc://127.0.0.1:{port}", "--timeout", "4")
    took = time.monotonic() - started
    assert done.returncode == 1, done.stdout + done.stderr
    [line] = [line for line in done.stdout.splitlines() if line.startswith(f"{path}:")]
    assert "not confirmed" in line and "Traceback" not in done.stderr
    # The server took no byte of the first file, so the second is not tried: the command waits one timeout, not two.
    [second] = [line for line in done.stdout.splitlines() if line.startswith(f"{other}:")]
    assert "not tried" in second and path.name in second
    assert done.stdout.splitlines()[-1].endswith(": 2 not confirmed")
    # The rest is the interpreter starting and importing torch and pyarrow.
    assert took < 4 + 20, took


def test_jobs_sends_files_at_once_and_run_id_narrows_a_folder(tmp_path):
    folder = tmp_path / "out"
    for rank in range(3):
        by_hand(folder / f"many.rank{rank}.jsonl", "many", rank, range(25))
    by_hand(folder / "other.rank0.jsonl", "other", 0, range(5))
    server = Server(tmp_path / "store")
    try:
        done = send(tmp_path, str(folder), "--run-id", "many", "--jobs", "3", "--endpoint", server.endpoint)
    finally:
        assert server.terminate() == 0
    assert done.returncode == 0, done.stdout + done.stderr
    assert len([line for line in done.stdout.splitlines() if "sent whole (" in line]) == 3
    assert "other.rank0.jsonl" not in done.stdout and "3 files for" in done.stdout.splitlines()[-1]
    for rank in range(3):
        assert stored_steps(tmp_path / "store", "many", rank) == list(range(25))
    assert not (tmp_path / "store" / "runs" / "other").exists()


def test_a_second_writers_file_is_not_sent_and_the_exit_code_says_so(tmp_path):
    first, second = tmp_path / "two.rank0.jsonl", tmp_path / "two.rank0.4242.jsonl"
    by_hand(first, "two", 0, range(10))
    by_hand(second, "two", 0, range(10, 20))
    server = Server(tmp_path / "store")
    try:
        done = send(tmp_path, str(tmp_path), "--endpoint", server.endpoint)
    finally:
        assert server.terminate() == 0
    assert done.returncode == 1, done.stdout + done.stderr
    assert "sent whole" in lines_of(done.stdout, first.name)[0]
    assert "not sent" in lines_of(done.stdout, second.name)[0]
    assert done.stdout.splitlines()[-1].endswith(": 1 sent whole, 1 not sent")
    assert stored_steps(tmp_path / "store", "two", 0) == list(range(10))


def test_a_gzip_records_file_is_sent_whole(tmp_path):
    from tensorquill.sink import gzip_member

    path = tmp_path / "zipped.rank0.jsonl.gz"
    lines = [json.dumps({"schema_version": 1, "run_id": "zipped", "rank": 0, "step": s, "ts": 1.0}) + "\n"
             for s in range(40)]
    # Two members, as the sink writes one a flush.
    path.write_bytes(gzip_member("".join(lines[:25]).encode()) + gzip_member("".join(lines[25:]).encode()))
    server = Server(tmp_path / "store")
    try:
        done = send(tmp_path, str(path), "--endpoint", server.endpoint)
    finally:
        assert server.terminate() == 0
    assert done.returncode == 0, done.stdout + done.stderr
    [line] = lines_of(done.stdout, path.name)
    assert "run zipped, rank 0" in line and "sent whole" in line
    assert stored_steps(tmp_path / "store", "zipped", 0) == list(range(40))


def test_a_last_line_cut_short_is_named_and_the_whole_lines_are_stored(tmp_path):
    # A preempted job killed in the middle of a write: its last line has no newline, and no sender ever sends it.
    path = tmp_path / "cut.rank0.jsonl"
    by_hand(path, "cut", 0, range(12), extra='{"schema_version": 1, "run_id": "cut", "ra')
    server = Server(tmp_path / "store")
    try:
        done = send(tmp_path, str(path), "--endpoint", server.endpoint, "--timeout", "10")
    finally:
        assert server.terminate() == 0
    assert done.returncode == 1, done.stdout + done.stderr
    [line] = lines_of(done.stdout, path.name)
    assert "not confirmed" in line and "no newline" in line and "does not look finished" in line
    assert stored_steps(tmp_path / "store", "cut", 0) == list(range(12))


def test_a_wrong_token_is_said_as_the_token_and_never_printed(tmp_path):
    for rank in range(2):
        by_hand(tmp_path / "out" / f"tok.rank{rank}.jsonl", "tok", rank, range(5))
    server = Server(tmp_path / "store", token="right-token-1234")
    try:
        done = send(tmp_path, "out", "--endpoint", server.endpoint, "--timeout", "5", token="wrong-token-5678")
    finally:
        assert server.terminate() == 0
    assert done.returncode == 1, done.stdout + done.stderr
    first, second = [line for line in done.stdout.splitlines() if ": run tok, rank" in line]
    assert "TENSORQUILL_TOKEN" in first and "not confirmed" in first
    # The files after it would meet the same refusal: not tried, and said as the token, not as a server out of reach.
    assert "not tried" in second and "token" in second and "could not be reached" not in second
    assert "wrong-token-5678" not in done.stdout + done.stderr and "right-token-1234" not in done.stdout + done.stderr


def test_not_tried_never_says_bytes_were_not_taken_when_the_offset_came_from_another_store(tmp_path):
    for rank in range(2):
        by_hand(tmp_path / "out" / f"gone.rank{rank}.jsonl", "gone", rank, range(5))
    first = Server(tmp_path / "store-a")
    try:
        assert send(tmp_path, "out", "--endpoint", first.endpoint).returncode == 0
    finally:
        assert first.terminate() == 0
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    done = send(tmp_path, "out", "--endpoint", f"grpc://127.0.0.1:{port}", "--timeout", "3")
    assert done.returncode == 1, done.stdout + done.stderr
    second = [line for line in done.stdout.splitlines() if line.startswith(str(Path("out") / "gone.rank1.jsonl"))][0]
    assert "not tried" in second and "could not be reached" in second and "byte" not in second


# --- Faults a review found at 7c4c3baa (Dec 4, 2026), each test failing there; moved here from the reviewer's file.


def _lines(path, run_id, rank, attempt, steps):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        for step in steps:
            file.write(json.dumps({"schema_version": 1, "run_id": run_id, "rank": rank, "attempt": attempt,
                                   "step": step, "ts": 1.0, "grad_norm": 0.5}) + "\n")


def _rank0(store, run_id):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        status = tensorquill.evidence.read_watchdog(store / "runs" / run_id / "watchdog.json")
        ranks = (status or {}).get("run", status or {}).get("ranks") or []
        if ranks and ranks[0].get("stream") != "open":
            return ranks[0]
        time.sleep(0.1)
    raise AssertionError("no status for rank 0")


def test_a_renamed_records_file_whose_lines_the_server_never_got_is_not_sent_whole(tmp_path):
    # copy.rank0.jsonl holds run "real"'s records (a file renamed or copied by hand). The run ID comes from the name,
    # the sender skips every line as another run's, the offset reaches the end, and at 7c4c3baa the line says
    # "sent whole (910 bytes confirmed)" with exit 0 while the server stored no row.
    by_hand(tmp_path / "out" / "copy.rank0.jsonl", "real", 0, range(10))
    server = Server(tmp_path / "store")
    try:
        result = send(tmp_path, "out", "--endpoint", server.endpoint, "--timeout", "20")
    finally:
        server.terminate()
    stored = stored_steps(tmp_path / "store", "copy", 0) + (
        stored_steps(tmp_path / "store", "real", 0) if (tmp_path / "store" / "runs" / "real").exists() else [])
    assert stored == list(range(10)) or (result.returncode == 1 and "sent whole" not in result.stdout), (
        result.returncode, result.stdout, stored)


def test_a_file_named_otherwise_holding_two_runs_is_not_sent_whole_with_one_runs_lines_left(tmp_path):
    # train.jsonl (a sink path of the user's own, written by two runs one after the other): the run ID is the first
    # record's; at 7c4c3baa the second run's five lines are skipped and the file is "sent whole", exit 0.
    by_hand(tmp_path / "out" / "train.jsonl", "runx", 0, range(5))
    by_hand(tmp_path / "out" / "train.jsonl", "runy", 0, range(5, 10))
    server = Server(tmp_path / "store")
    try:
        result = send(tmp_path, "out", "--endpoint", server.endpoint, "--timeout", "20")
    finally:
        server.terminate()
    has_y = (tmp_path / "store" / "runs" / "runy").exists()
    assert has_y or (result.returncode == 1 and "sent whole" not in result.stdout), (result.returncode, result.stdout)


def test_a_rank_with_no_end_marker_does_not_read_finished_on_the_server(tmp_path):
    # A preempted job's rank: no end marker. At 7c4c3baa it was sent with no end declared, the stream closed cleanly,
    # and the server read the rank "finished", as a rank whose session closed; a live stream of the same job read
    # dropped. Since Dec 5, 2026 send declares the end message and sends none (FlightSender(end_unknown=True)), and the
    # server records the rank as closed without notice (watchdog.rs, DeclaredWithoutEnd).
    _lines(tmp_path / "out" / "r.rank0.jsonl", "r", 0, 2000, range(10))
    server = Server(tmp_path / "store")
    try:
        result = send(tmp_path, "out", "--endpoint", server.endpoint, "--timeout", "20")
        rank = _rank0(tmp_path / "store", "r")
    finally:
        server.terminate()
    assert result.returncode == 0, result.stdout
    assert "sent whole" in result.stdout and "does not look finished" in result.stdout, result.stdout
    # What the server's status reads for it: the rank ended without notice, seen as a clean close that sent no end,
    # and its stream dropped; its state is not finished (it was "reconnecting" when read 0.2 s after, Dec 5, 2026, and
    # follows the server's silence rules from there).
    assert rank["ended"] == {"seen": "clean_close_without_end", "state": "without_notice"}, rank
    assert (rank["stream"], rank["last_step"]) == ("dropped", 9), rank
    assert rank["state"] != "finished", rank


def test_a_resend_whose_record_differs_from_the_stored_one_is_not_confirmed_and_names_the_conflict(tmp_path):
    # The upload proof (Dec 5, 2026): a file sent whole, then one record's value changed in place (its step kept, the
    # file's size the same) and the file sent again with --from-start. The server stores nothing over the stored row:
    # it answers the changed record "conflict" and the other nine "replayed", and records the conflict in the rank's
    # ledger. The command's line says the file is not confirmed and names the one conflict; exit 1.
    path = tmp_path / "out" / "c.rank0.jsonl"
    by_hand(path, "c", 0, range(10))
    store = tmp_path / "store"
    server = Server(store)
    try:
        first = send(tmp_path, "out", "--endpoint", server.endpoint, "--timeout", "20")
        assert first.returncode == 0 and "sent whole" in first.stdout, first.stdout + first.stderr
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        changed = lines[4].replace('"grad_norm": 0.5', '"grad_norm": 0.6')
        assert changed != lines[4] and len(changed) == len(lines[4]) and json.loads(changed)["step"] == 4
        path.write_text("".join([*lines[:4], changed, *lines[5:]]), encoding="utf-8")
        again = send(tmp_path, "out", "--endpoint", server.endpoint, "--timeout", "20", "--from-start")
        # Sent again with no option: nothing is owed past the saved offset, and the count kept in the offset file says
        # the same.
        third = send(tmp_path, "out", "--endpoint", server.endpoint, "--timeout", "20")
    finally:
        server.terminate()
    for result in (again, third):
        assert result.returncode == 1, result.stdout + result.stderr
        [line] = lines_of(result.stdout, path.name)
        assert "not confirmed" in line and "the server answered 1 conflict for records of the file" in line, line
        assert "sent whole" not in line and "not sent again" not in line, line
    findings = [finding for entry in sorted((store / "runs" / "c").glob("rank=0/attempt=*/ledger/*.json"))
                for finding in json.loads(entry.read_text(encoding="utf-8")).get("findings", [])]
    assert [(f["kind"], f["step"]) for f in findings] == [("conflict", 4)], findings
    assert findings[0]["sent_sha256"] != findings[0]["stored_sha256"], findings
    assert stored_steps(store, "c", 0) == list(range(10))  # the stored rows stay as first sent


def test_an_earlier_attempts_end_marker_is_not_told_as_the_later_attempts_end(tmp_path):
    # Two files of rank 0 (a restart that wrote a file of its own name): zz.jsonl, attempt 1000, closed with its
    # marker; r.rank0.jsonl, attempt 2000, killed. zz.jsonl sorts last, so its "closed" goes out last, with no
    # sender_attempt, and at 7c4c3baa the server reads attempt 2000 as ended closed.
    _lines(tmp_path / "out" / "r.rank0.jsonl", "r", 0, 2000, range(10, 20))
    _lines(tmp_path / "out" / "zz.jsonl", "r", 0, 1000, range(0, 10))
    assert write_end_marker(tmp_path / "out" / "zz.jsonl", run_id="r", rank=0, attempt=1000)
    server = Server(tmp_path / "store")
    try:
        send(tmp_path, "out", "--endpoint", server.endpoint, "--timeout", "20")
        rank = _rank0(tmp_path / "store", "r")
    finally:
        server.terminate()
    assert not (rank.get("attempt") == 2000 and (rank.get("ended") or {}).get("state") == "closed"), rank


def test_a_reachable_server_refusing_one_file_is_not_taken_for_unreachable(tmp_path):
    # a.rank0.jsonl's first line makes a batch past the server's 64 MiB message limit (OUT_OF_RANGE). At 7c4c3baa
    # that reads as "took no byte", and b.rank0.jsonl, which the server would take, is "not tried ... once the server
    # can be reached": every later run of the command stops at the same file, so b is never sent from the folder.
    out = tmp_path / "out"
    out.mkdir()
    with open(out / "a.rank0.jsonl", "w", encoding="utf-8") as file:
        file.write(json.dumps({"schema_version": 1, "run_id": "a", "rank": 0, "step": 0, "ts": 1.0,
                               "note": "x" * (70 * 1024 * 1024)}) + "\n")
    by_hand(out / "b.rank0.jsonl", "b", 0, range(5))
    server = Server(tmp_path / "store")
    try:
        result = send(tmp_path, "out", "--endpoint", server.endpoint, "--timeout", "15", timeout=300)
    finally:
        server.terminate()
    assert result.returncode == 1
    assert "not tried" not in result.stdout, result.stdout
    assert stored_steps(tmp_path / "store", "b", 0) == list(range(5))


def test_a_line_past_64_mib_with_its_newline_is_not_said_to_have_no_newline(tmp_path):
    # Left from the fix wave of Dec 6, 2026: the sender does not read a line of more than 64 MiB, and the command said
    # of such a line, newline and all, "a line with no newline (cut short when its writer stopped)".
    out = tmp_path / "out"
    out.mkdir()
    with open(out / "a.rank0.jsonl", "w", encoding="utf-8") as file:
        file.write(json.dumps({"schema_version": 1, "run_id": "a", "rank": 0, "step": 0, "ts": 1.0,
                               "note": "x" * (70 * 1024 * 1024)}) + "\n")
    server = Server(tmp_path / "store")
    try:
        result = send(tmp_path, "out", "--endpoint", server.endpoint, "--timeout", "10", timeout=300)
    finally:
        server.terminate()
    assert result.returncode == 1
    assert "no newline" not in result.stdout and "64 MiB" in result.stdout, result.stdout


def test_an_unreadable_file_is_not_said_to_end_in_a_line_cut_short(tmp_path):
    # At 7c4c3baa read_lines swallows the PermissionError and returns no line, so the reason given is "a line with no
    # newline (cut short when its writer stopped)" for a file of whole lines that cannot be opened.
    path = tmp_path / "out" / "r.rank0.jsonl"
    by_hand(path, "r", 0, range(5))
    os.chmod(path, 0)
    server = Server(tmp_path / "store")
    try:
        result = send(tmp_path, "out", "--endpoint", server.endpoint, "--timeout", "10")
    finally:
        os.chmod(path, 0o600)
        server.terminate()
    assert result.returncode == 1
    assert "no newline" not in result.stdout, result.stdout


def test_a_plain_file_and_its_gzip_form_given_by_name_are_not_both_sent_and_a_second_run_sends_nothing(tmp_path):
    # Given by name, x.rank0.jsonl.gz is not passed over as it is in a folder: both forms are sent as rank 0, they
    # share x.rank0.offset, each send rebinds it, and at 7c4c3baa a second run says "sent whole" again.
    out = tmp_path / "out"
    by_hand(out / "r.rank0.jsonl", "r", 0, range(10))
    (out / "r.rank0.jsonl.gz").write_bytes(gzip.compress((out / "r.rank0.jsonl").read_bytes()))
    server = Server(tmp_path / "store")
    try:
        args = ("out/r.rank0.jsonl", "out/r.rank0.jsonl.gz", "--endpoint", server.endpoint, "--timeout", "20")
        send(tmp_path, *args)
        second = send(tmp_path, *args)
    finally:
        server.terminate()
    assert "sent whole" not in second.stdout, second.stdout


def test_an_earlier_attempts_end_sent_alone_is_told_as_its_own_attempts(tmp_path):
    # The newer attempt's file (killed, no marker) is sent first by name; then the older attempt's file, closed with its
    # marker, alone. Its end is the newest among the files of this send, so it is told, with its attempt set on the
    # sender: the server must not read it as the end of attempt 2000, which it already holds.
    _lines(tmp_path / "out" / "r.rank0.jsonl", "r", 0, 2000, range(10, 20))
    _lines(tmp_path / "out" / "zz.jsonl", "r", 0, 1000, range(0, 10))
    assert write_end_marker(tmp_path / "out" / "zz.jsonl", run_id="r", rank=0, attempt=1000)
    server = Server(tmp_path / "store")
    try:
        assert send(tmp_path, "out/r.rank0.jsonl", "--endpoint", server.endpoint, "--timeout", "20").returncode == 0
        send(tmp_path, "out/zz.jsonl", "--endpoint", server.endpoint, "--timeout", "20")
        time.sleep(1.0)
        rank = _rank0(tmp_path / "store", "r")
    finally:
        server.terminate()
    assert not (rank.get("attempt") == 2000 and (rank.get("ended") or {}).get("state") == "closed"), rank


# --- The second review (at 8118db3b, Dec 5, 2026): the decided behaviour, written before it.


def test_a_saved_offset_is_named_and_from_start_sends_the_run_again(tmp_path):
    out = tmp_path / "out"
    by_hand(out / "lost.rank0.jsonl", "lost", 0, range(20))
    store = tmp_path / "store"
    server = Server(store)
    try:
        assert send(tmp_path, str(out), "--endpoint", server.endpoint).returncode == 0
    finally:
        assert server.terminate() == 0
    shutil.rmtree(store / "runs")  # the run is removed; store.json, the store ID, stays
    server = Server(store)
    try:
        again = send(tmp_path, str(out), "--endpoint", server.endpoint)
        anew = send(tmp_path, str(out), "--from-start", "--endpoint", server.endpoint)
        time.sleep(0.6)  # past the server's flush interval
        held = stored_steps(store, "lost", 0)
    finally:
        assert server.terminate() == 0
    # Without --from-start the file is not sent: its line says that rests on the offset saved beside it, names the
    # option, and the summary counts it apart from the files sent whole. Exit 0 stays (the store ID matched).
    assert again.returncode == 0, again.stdout + again.stderr
    [line] = lines_of(again.stdout, "lost.rank0.jsonl")
    assert "offset saved beside it" in line and "--from-start" in line and "sent whole" not in line
    assert again.stdout.splitlines()[-1].endswith(": 1 resting on a saved offset")
    # With it, every byte goes again from the first, the server answers for every record, and the store has the run.
    assert anew.returncode == 0, anew.stdout + anew.stderr
    assert "sent whole" in lines_of(anew.stdout, "lost.rank0.jsonl")[0]
    assert held == list(range(20))


def test_an_offset_that_cannot_be_saved_beside_the_file_and_offsets_elsewhere(tmp_path):
    out = tmp_path / "ro"
    path = out / "ro.rank0.jsonl"
    by_hand(path, "ro", 0, range(15))
    os.chmod(out, 0o555)  # a read-only folder or mount: the records can be read, nothing can be written beside them
    kept = tmp_path / "kept"
    server = Server(tmp_path / "store")
    try:
        first = send(tmp_path, str(out), "--endpoint", server.endpoint, "--timeout", "20")
        elsewhere = send(tmp_path, str(out), "--offsets", str(kept), "--endpoint", server.endpoint)
        again = send(tmp_path, str(out), "--offsets", str(kept), "--endpoint", server.endpoint)
    finally:
        os.chmod(out, 0o755)
        assert server.terminate() == 0
    # Confirmed whole by the server: it counts so for the exit code, and the line says the offset was not saved.
    assert first.returncode == 0, first.stdout + first.stderr
    [line] = lines_of(first.stdout, path.name)
    assert "confirmed whole by the server" in line and "could not be saved" in line and "--offsets" in line
    assert stored_steps(tmp_path / "store", "ro", 0) == list(range(15))
    # --offsets keeps the offset files in another folder, named by the file's name and a hash of its path.
    assert elsewhere.returncode == 0, elsewhere.stdout + elsewhere.stderr
    [saved] = list(kept.glob("ro.rank0.jsonl.*.offset"))
    assert json.loads(saved.read_text())["offset"] == path.stat().st_size
    assert "offset saved" in lines_of(again.stdout, path.name)[0] and again.returncode == 0
    assert not (out / "ro.rank0.offset").exists()


def test_a_damaged_gzip_file_is_said_damaged_and_a_folder_named_like_a_records_file_is_passed_over(tmp_path):
    from tensorquill.sink import gzip_member

    out = tmp_path / "out"
    out.mkdir()
    good = "".join(json.dumps({"schema_version": 1, "run_id": "z", "rank": 0, "step": s, "ts": 1.0}) + "\n"
                   for s in range(5))
    # A whole member, then bytes that begin as a gzip member and are not one.
    (out / "z.rank0.jsonl.gz").write_bytes(gzip_member(good.encode()) + b"\x1f\x8b\x08\x00" + bytes(range(256)) * 4)
    (out / "y.rank0.jsonl.gz").write_bytes(b"this is not gzip at all\n" * 20)  # no gzip member anywhere
    (out / "d.rank0.jsonl").mkdir()  # a folder named like a records file
    server = Server(tmp_path / "store")
    try:
        done = send(tmp_path, str(out), "--endpoint", server.endpoint, "--timeout", "10")
    finally:
        assert server.terminate() == 0
    assert done.returncode == 1, done.stdout + done.stderr
    for name in ("z.rank0.jsonl.gz", "y.rank0.jsonl.gz"):
        [line] = lines_of(done.stdout, name)
        assert "not confirmed" in line and "damaged" in line and "no newline" not in line, line
    [folder] = lines_of(done.stdout, "d.rank0.jsonl")
    assert "passed over" in folder and "folder" in folder
    assert stored_steps(tmp_path / "store", "z", 0) == list(range(5))


def test_a_server_that_never_answers_ends_the_files_in_flight_at_the_first_verdict(tmp_path):
    out = tmp_path / "out"
    for rank in range(4):
        by_hand(out / f"mute.rank{rank}.jsonl", "mute", rank, range(5))
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(16)  # takes the connection, never speaks HTTP/2
    try:
        started = time.monotonic()
        done = send(tmp_path, str(out), "--endpoint", f"grpc://127.0.0.1:{listener.getsockname()[1]}",
                    "--timeout", "5", "--jobs", "2")
        took = time.monotonic() - started
    finally:
        listener.close()
    assert done.returncode == 1, done.stdout + done.stderr
    lines = [line for line in done.stdout.splitlines() if ": run mute, rank" in line]
    assert sum("not tried" in line for line in lines) >= 2, done.stdout
    assert any("answered nothing" in line for line in lines), done.stdout
    assert took < 5 + 20, took  # one timeout, not two rounds of two; the rest is starting Python


def test_a_server_that_never_answers_is_said_so_for_a_file_of_one_unfinished_line(tmp_path):
    """The only bytes not sent are a line with no newline, and the server took the connection and never spoke:
    the file's line says the server answered nothing, not that its last line is unfinished."""
    out = tmp_path / "out"
    out.mkdir()
    record = {"schema_version": 1, "run_id": "mute", "rank": 0, "step": 0, "ts": 1.0}
    (out / "mute.rank0.jsonl").write_text(json.dumps(record))
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(16)
    try:
        done = send(tmp_path, str(out), "--endpoint", f"grpc://127.0.0.1:{listener.getsockname()[1]}",
                    "--timeout", "5")
    finally:
        listener.close()
    assert done.returncode == 1, done.stdout + done.stderr
    [line] = lines_of(done.stdout, "mute.rank0.jsonl")
    assert "answered nothing within 5 s" in line and "no newline" not in line, line


def big(folder: Path, run_id: str, steps: int = 150_000) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{run_id}.rank0.jsonl", "w", encoding="utf-8") as file:
        for step in range(steps):
            file.write(json.dumps({"schema_version": 1, "run_id": run_id, "rank": 0, "step": step, "ts": 1.0,
                                   "grad_norm": 0.5, "loss": 1.0}) + "\n")


def test_ctrl_c_with_jobs_ends_within_seconds_keeps_what_was_confirmed_and_exits_130(tmp_path):
    folder = tmp_path / "big"
    big(folder, "big1")
    big(folder, "big2")
    server = Server(tmp_path / "store")
    try:
        env = {k: v for k, v in os.environ.items() if k not in SENDER_ENV}
        env["PYTHONPATH"] = os.pathsep.join([str(SRC), *filter(None, [os.environ.get("PYTHONPATH")])])
        child = subprocess.Popen([sys.executable, "-m", "tensorquill", "send", str(folder), "--jobs", "2",
                                  "--endpoint", server.endpoint], cwd=tmp_path, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True)
        deadline = time.monotonic() + 60
        while not (folder / "big1.rank0.offset").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert child.poll() is None, "the send ended before it could be interrupted"
        child.send_signal(signal.SIGINT)
        stopped = time.monotonic()
        out, err = child.communicate(timeout=120)
        took = time.monotonic() - stopped
    finally:
        assert server.terminate() == 0
    assert child.returncode == 130, (child.returncode, out, err[-2000:])
    assert "Traceback" not in err, err[-2000:]
    assert took < 8, took
    said = [line for line in (out + err).splitlines() if "interrupted" in line]
    assert len(said) == 1 and "kept" in said[0] and "again" in said[0], out + err
    assert json.loads((folder / "big1.rank0.offset").read_text())["offset"] > 0  # what was confirmed is kept


def test_a_send_in_flight_ends_when_another_files_verdict_comes(tmp_path):
    # In process: the stop that another file's verdict sets ends this file's send where it is, long before its own
    # --timeout, against a server that takes the connection and never answers.
    import threading

    from tensorquill.send import find_files, send_one

    by_hand(tmp_path / "out" / "held.rank0.jsonl", "held", 0, range(5))
    [file] = find_files([tmp_path / "out"], None)
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(16)
    stop = threading.Event()
    timer = threading.Timer(1.0, stop.set)
    try:
        timer.start()
        started = time.monotonic()
        result = send_one(file, f"grpc://127.0.0.1:{listener.getsockname()[1]}", 60.0, None, stop=stop)
        took = time.monotonic() - started
    finally:
        timer.cancel()
        listener.close()
    assert took < 10, took
    assert result["outcome"] == "not_confirmed" and "ended" in result["words"], result


def test_a_send_ended_by_another_files_verdict_leaves_nothing_running_and_says_nothing_later(tmp_path, capfd):
    """The stop that ends a send ends its sender too, silently: its close returns at once and says no line, and the
    sender's thread ends at its next look at the clock, which inside a call the server never answers is when gRPC
    gives up on the connection: here within a moment of the listener's closing, held to 4 s (about 19 s with the
    listener left open, measured Dec 10, 2026 on macOS). So no line of this send reaches standard error later, in
    whatever runs next in the process. Before Dec 10, 2026 the close ran on to its timeout and then said the file's
    bytes were not confirmed, which `test_sender_refused_run_id.py`'s close check, running at that moment, read as
    its own line."""
    import threading

    from tensorquill.send import find_files, send_one

    by_hand(tmp_path / "out" / "held.rank0.jsonl", "held", 0, range(5))
    [file] = find_files([tmp_path / "out"], None)
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(16)
    stop = threading.Event()
    timer = threading.Timer(0.5, stop.set)
    there = set(threading.enumerate())
    try:
        timer.start()
        result = send_one(file, f"grpc://127.0.0.1:{listener.getsockname()[1]}", 10.0, None, stop=stop)
    finally:
        timer.cancel()
        listener.close()
    assert result["outcome"] == "not_confirmed" and "ended" in result["words"], result
    started = time.monotonic()
    running = ["?"]
    while running and time.monotonic() - started < 4.0:
        time.sleep(0.05)
        running = [thread.name for thread in threading.enumerate() if thread not in there and thread.is_alive()
                   and thread.name in ("tensorquill-send-close", "tensorquill-flight-rank0")]
    assert running == [], running
    assert "held.rank0.jsonl" not in capfd.readouterr().err


# --- Moved from the second review's file (test_send_and_fallback_review.py, at 8118db3b): its first case, a store
# that lost the run, is held as decided by test_a_saved_offset_is_named_and_from_start_sends_the_run_again (exit 0
# stays, the line names the saved offset and --from-start, and --from-start makes the store whole again).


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


def test_a_server_that_never_answers_within_a_short_timeout_still_reports_answered_nothing(tmp_path):
    """When --timeout is shorter than CONNECT_SECONDS, gRPC raises Deadline Exceeded instead of
    'before receiving SETTINGS frame'; the sender still reports answered_nothing and send reports silent."""
    from pathlib import Path

    from tensorquill import send as send_mod

    out = tmp_path / "out"
    for rank in range(2):
        by_hand(out / f"mute.rank{rank}.jsonl", "mute", rank, range(5))
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(16)
    try:
        done = send(tmp_path, str(out), "--endpoint", f"grpc://127.0.0.1:{listener.getsockname()[1]}",
                    "--timeout", "0.8")
    finally:
        listener.close()
    assert done.returncode == 1, done.stdout + done.stderr
    lines = [line for line in done.stdout.splitlines() if ": run mute, rank" in line]
    assert any("answered nothing" in line for line in lines), done.stdout
    assert any("not tried" in line and "answered nothing" in line for line in lines), done.stdout
    assert "before receiving SETTINGS frame" not in Path(send_mod.__file__).read_text(encoding="utf-8")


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
    assert child.returncode == 130
    assert "Traceback" not in err, err[-2000:]
