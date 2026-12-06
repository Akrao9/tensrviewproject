"""A records file sent again is now compared with the stored rows value by value (lane S3, Dec 5, 2026): until then a
record whose hash and place equalled the stored ones was replayed on them alone. What must not change is held here,
end to end, with the SDK's own rows: a captured run sent again from its first byte (`send --from-start`) is replayed
whole, with no conflict and nothing unproven, after a restart of the server too and in its gzip form; and a file the
server's folder route stored is replayed whole when the sender sends it again, and the other way round (two
converters of one line, Python's `record_to_row` and the server's Rust one, must give equal rows now, where until
lane S3 they had only to give equal hashes and places).

Every test runs the command and the real `tensorquill-server` as child processes. Needs the server binary
(`cargo build --manifest-path server/Cargo.toml`) and pyarrow; skipped without them.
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

import conftest

pytest.importorskip("pyarrow.flight")
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

import tensorquill  # noqa: E402
from tensorquill.sink import gzip_member  # noqa: E402

_NAMED = os.environ.get(conftest.SERVER_BIN_ENV)
BINARY = Path(_NAMED) if _NAMED else conftest.built_server_binary()
pytestmark = pytest.mark.skipif(BINARY is None, reason="tensorquill-server is not built")


@pytest.fixture(autouse=True)
def _back_to(monkeypatch):
    # `captured` changes the working folder (the capture writes tensorquill-out/ there); this puts it back.
    monkeypatch.chdir(os.getcwd())

SRC = Path(tensorquill.__file__).resolve().parents[1]
SENDER_ENV = ("TENSORQUILL_ENDPOINT", "TENSORQUILL_TOKEN", "TENSORQUILL_TLS_CA")


def _env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in SENDER_ENV}
    env["PYTHONPATH"] = os.pathsep.join([str(SRC), *filter(None, [os.environ.get("PYTHONPATH")])])
    return env


class Server:
    """The binary on loopback, or reading a records folder (`records`), storing in `store`."""

    def __init__(self, store: Path, records: Path | None = None) -> None:
        where = ["--records", str(records)] if records else ["--listen", "127.0.0.1:0"]
        self.process = subprocess.Popen(
            [str(BINARY), *where, "--store", str(store), "--flush-seconds", "0.2", "--watchdog-seconds", "0.2",
             "--catalog", "off"],
            stdout=subprocess.PIPE if not records else subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True,
            env=_env(),
        )
        if not records:
            line = self.process.stdout.readline()  # "tensorquill-server listening on 127.0.0.1:PORT"
            self.endpoint = f"grpc://127.0.0.1:{int(line.rsplit(':', 1)[1])}"

    def terminate(self) -> int:
        self.process.send_signal(signal.SIGTERM)
        code = self.process.wait(30)
        if self.process.stdout:
            self.process.stdout.close()
        return code


def send(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "tensorquill", "send", "--timeout", "60", *args], cwd=cwd,
                          env=_env(), capture_output=True, text=True, timeout=120)


def captured(tmp_path: Path, run_id: str, steps: int = 30) -> Path:
    """Rank 0 of a run captured by `tensorquill.init` with no endpoint and closed, in `tmp_path`: layers, gradient
    norms, the learning rate and the loss, as a job writes them."""
    os.chdir(tmp_path)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    session = tensorquill.init(model, run_id=run_id, every=5, endpoint=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = model(torch.randn(4, 8)).pow(2).mean()
        loss.backward()
        optimizer.step()
        session.log({"loss": loss.item()})
    session.close()
    return tmp_path / "tensorquill-out" / f"{run_id}.rank0.jsonl"


def findings(store: Path, run_id: str) -> list[dict]:
    return [finding for entry in sorted((store / "runs" / run_id).glob("rank=*/attempt=*/ledger/*.json"))
            for finding in json.loads(entry.read_text(encoding="utf-8")).get("findings", [])]


def whole(result: subprocess.CompletedProcess, name: str) -> None:
    assert result.returncode == 0, result.stdout + result.stderr
    [line] = [line for line in result.stdout.splitlines() if name in line]
    assert "sent whole" in line and "conflict" not in line and "unproven" not in line, line


def test_a_captured_run_sent_again_from_its_first_byte_is_replayed_whole_also_after_a_restart(tmp_path):
    path = captured(tmp_path, "again")
    store = tmp_path / "store"
    server = Server(store)
    try:
        whole(send(tmp_path, str(path), "--endpoint", server.endpoint), path.name)
        whole(send(tmp_path, str(path), "--endpoint", server.endpoint, "--from-start"), path.name)
    finally:
        assert server.terminate() == 0
    server = Server(store)
    try:
        whole(send(tmp_path, str(path), "--endpoint", server.endpoint, "--from-start"), path.name)
    finally:
        assert server.terminate() == 0
    assert findings(store, "again") == []


def test_its_gzip_form_sent_again_from_its_first_byte_is_replayed_whole(tmp_path):
    lines = captured(tmp_path, "zipped").read_bytes().splitlines(keepends=True)
    folder = tmp_path / "zipped"
    folder.mkdir()
    path = folder / "zipped.rank0.jsonl.gz"
    # Members of seven lines, as the sink writes one a flush.
    path.write_bytes(b"".join(gzip_member(b"".join(lines[at:at + 7])) for at in range(0, len(lines), 7)))
    store = tmp_path / "store"
    server = Server(store)
    try:
        whole(send(tmp_path, str(path), "--endpoint", server.endpoint), path.name)
        whole(send(tmp_path, str(path), "--endpoint", server.endpoint, "--from-start"), path.name)
    finally:
        assert server.terminate() == 0
    assert findings(store, "zipped") == []


def _read_by_the_folder_route(records: Path, store: Path, name: str, size: int) -> None:
    """The server reads `records` into `store` until its offset of `name` is the file's size, then stops."""
    server = Server(store, records=records)
    offset = store / "folder" / f"{name}.json"
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if offset.exists() and json.loads(offset.read_text(encoding="utf-8")).get("offset") == size:
                break
            time.sleep(0.1)
        else:
            raise AssertionError(f"the folder route did not read {name} whole")
    finally:
        assert server.terminate() == 0


def test_a_file_the_folder_route_stored_is_replayed_whole_when_sent_and_the_other_way_round(tmp_path):
    path = captured(tmp_path, "routes", steps=40)
    size = path.stat().st_size
    records = path.parent
    # The folder route first, then the sender from the first byte.
    first = tmp_path / "folder-first"
    _read_by_the_folder_route(records, first, path.name, size)
    server = Server(first)
    try:
        whole(send(tmp_path, str(path), "--endpoint", server.endpoint, "--from-start"), path.name)
    finally:
        assert server.terminate() == 0
    assert findings(first, "routes") == []
    # The sender first, then the folder route from the first byte (its offsets are its own): every record it reads
    # is judged against the parts the sender's rows made, and none is a finding.
    second = tmp_path / "sender-first"
    server = Server(second)
    try:
        whole(send(tmp_path, str(path), "--endpoint", server.endpoint), path.name)
    finally:
        assert server.terminate() == 0
    _read_by_the_folder_route(records, second, path.name, size)
    assert findings(second, "routes") == []


def _rich(path: Path, run_id: str, steps: int) -> None:
    """Records written by hand with what a converter can disagree on: nested keys of the record's own, text that is
    not ASCII, floats whose shortest text differs between languages (1e16, 1e-7, 1e300, 5e-324), integers past 2**53
    and past Int64, NaN and the infinities, booleans in a map, and the data, system, checkpoint, probe, layers and MoE
    objects."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        for step in range(steps):
            record = {
                "schema_version": 1, "run_id": run_id, "rank": 0, "attempt": 1, "step": step, "ts": 1.7e9 + step,
                "grad_norm": [1e16, 1e-7, 1e300, 5e-324, float("nan"), 0.1 + 0.2][step % 6],
                "lr": [1e-7, float("inf")],
                "scalars": {"loss": 2.5 - step / 100, "flag": step % 2 == 0, "big": 2**60, "nan": float("nan")},
                "layers": {"blocks.0": {"mean": -0.0, "std": 1e-7, "abs_max": 1e300, "zero_frac": 0.5}},
                "moe_stats": {"router.0": {"routed_tokens": 2**40, "entropy": 0.69}},
                "moe_counts": {"router.0": [1, 2**62, 0]},
                "grad_norms": {"blocks.0.weight": 1e16, "blöcke.1": 2.0},
                "data": {"source": "Ünïcødé ✓", "tokens": 2**53 + 1, "nested": {"a": [1, {"b": None}]}},
                "system": {"gpu_util": [0.5, None], "host": "nœud-1"},
                "checkpoint": {"path": "ckpt/étape-%d" % step, "bytes": 10**20},
                "probe": {"loss": 1e-7, "note": "π ≈ 3.14159"},
                "custom": {"z": 1, "a": {"y": [1e16, 2**70, "x"], "b": "é"}, "m": -0.0},
                "huge": 10**30,
            }
            file.write(json.dumps(record, ensure_ascii=step % 2 == 0) + "\n")


def test_rich_records_read_by_the_folder_route_and_sent_by_the_sender_give_equal_rows_both_ways(tmp_path):
    records = tmp_path / "rich"
    path = records / "rich.rank0.jsonl"
    _rich(path, "rich", 36)
    size = path.stat().st_size
    first = tmp_path / "folder-first"
    _read_by_the_folder_route(records, first, path.name, size)
    server = Server(first)
    try:
        whole(send(tmp_path, str(path), "--endpoint", server.endpoint, "--from-start"), path.name)
    finally:
        assert server.terminate() == 0
    assert findings(first, "rich") == []
    assert _stored_rows(first, "rich") == 36
    second = tmp_path / "sender-first"
    server = Server(second)
    try:
        whole(send(tmp_path, str(path), "--endpoint", server.endpoint), path.name)
    finally:
        assert server.terminate() == 0
    _read_by_the_folder_route(records, second, path.name, size)
    assert findings(second, "rich") == []
    assert _stored_rows(second, "rich") == 36


def _stored_rows(store: Path, run_id: str) -> int:
    parts = sorted((store / "runs" / run_id).glob("rank=0/attempt=*/part-*.parquet"))
    return sum(pq.read_metadata(part).num_rows for part in parts)
