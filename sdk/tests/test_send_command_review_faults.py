"""Faults a reviewer found in python -m tensorquill send (lane L, reviewed at 7c4c3baa on Dec 4, 2026). Each test
fails at that tip and states what the product's upload rule asks: every record is stored or proven an identical
replay, and nothing reads healthier than the data. Needs the server binary and pyarrow, as test_send_command.py.
Tests only.
"""

from __future__ import annotations

import gzip
import json
import os
import time

import pytest

pytest.importorskip("pyarrow.flight")

import tensorquill  # noqa: E402
from tensorquill.sink import write_end_marker  # noqa: E402
from test_send_command import BINARY, Server, by_hand, send, stored_steps  # noqa: E402

pytestmark = pytest.mark.skipif(BINARY is None, reason="tensorquill-server is not built")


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
    # A preempted job's rank: no end marker. At 7c4c3baa it is sent with no end declared, the stream closes cleanly,
    # and the server reads the rank "finished", as a rank whose session closed; a live stream of the same job read
    # dropped. Declaring the end message and sending none would read "without_notice" (watchdog.rs, DeclaredWithoutEnd).
    _lines(tmp_path / "out" / "r.rank0.jsonl", "r", 0, 2000, range(10))
    server = Server(tmp_path / "store")
    try:
        result = send(tmp_path, "out", "--endpoint", server.endpoint, "--timeout", "20")
        rank = _rank0(tmp_path / "store", "r")
    finally:
        server.terminate()
    assert result.returncode == 0, result.stdout
    assert not (rank.get("state") == "finished" and not rank.get("ended")), rank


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
