"""Lane GZ through the server: a gzip records file stores, by either route, the rows its plain twin stores.

- The sender's route (`flight.send_file`, the tail of `init(endpoint=...)`): the offset counts the file's own bytes
  and is a member's start; a sender started again resumes at it (nothing sent again from byte 0).
- The folder route (`tensorquill-server --records`): each conversion case of `fixtures/folder_route/cases.json`,
  written in both forms in two folders, is stored as the same row.
- The detectors judge a gzip file as its plain twin (`build_evidence` gives the same evidence).
- The stop's reason `disk_reserve` (part 2 of the lane) passes through the server unchanged, by the folder route.

The tests through the server need the flight extra and the server built under `server/target`, and skip without
them; the gzip twin's evidence needs neither.
"""

from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import conftest  # noqa: E402
import tensorquill  # noqa: E402
from tensorquill import evidence, flight, sink  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import record_generator  # noqa: E402

_named = os.environ.get(conftest.SERVER_BIN_ENV)
BINARY = Path(_named) if _named else conftest.built_server_binary()
_no_server = pytest.mark.skipif(BINARY is None or not BINARY.is_file(), reason="tensorquill-server is not built")


@pytest.fixture
def _flight_extra():
    pytest.importorskip("pyarrow.flight", reason="pyarrow is not installed")


def needs_server(test):
    """The server built under `server/target` and the flight extra; the test skips without either."""
    return _no_server(pytest.mark.usefixtures("_flight_extra")(test))

FOLDER_CASES = json.loads((HERE / "fixtures" / "folder_route" / "cases.json").read_text())["cases"]


def _env(tmp_path: Path) -> dict:
    scratch = tmp_path / "server-home"
    for name in ("state", "cache", "tmp"):
        (scratch / name).mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "TENSORQUILL_TOKEN"}
    env.update(XDG_STATE_HOME=str(scratch / "state"), XDG_CACHE_HOME=str(scratch / "cache"), TMPDIR=str(scratch / "tmp"))
    return env


class _Listening:
    def __init__(self, tmp_path: Path, store: Path) -> None:
        self.process = subprocess.Popen([str(BINARY), "--listen", "127.0.0.1:0", "--store", str(store),
                                         "--watchdog-seconds", "0.5"],
                                        stdout=subprocess.PIPE, text=True, env=_env(tmp_path))
        line = self.process.stdout.readline()
        self.endpoint = f"grpc://127.0.0.1:{int(line.rsplit(':', 1)[1])}"

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            try:
                self.process.wait(30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(30)
        self.process.stdout.close()


class _Folder:
    def __init__(self, tmp_path: Path, records: Path, store: Path) -> None:
        self.process = subprocess.Popen(
            [str(BINARY), "--records", str(records), "--store", str(store), "--flush-seconds", "0.2",
             "--watchdog-seconds", "0.5"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=_env(tmp_path))

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(30)


# A record's place in its file (the server's record proof, lane S2, Dec 2026): each form's own (a plain line's byte
# range, a gzip member's range and the line's index in it), so left out when the two forms are compared; the
# record's hash, record_sha256, is the line's whatever the form, and is kept.
PLACE_COLUMNS = ("source_start", "source_end", "source_line", "source_lines")


def _rows(store: Path, run_id: str, without: tuple[str, ...] = PLACE_COLUMNS) -> list[str]:
    """Every stored row of the run (step parts and scalars objects), each as sorted JSON text, sorted, without the
    columns `without` (by default its place in its file, PLACE_COLUMNS)."""
    import pyarrow.parquet as pq

    rows = []
    for part in sorted((store / "runs" / run_id).rglob("*.parquet")):
        rows.extend(json.dumps({key: value for key, value in row.items() if key not in without}, sort_keys=True,
                               default=str)
                    for row in pq.read_table(part, partitioning=None).to_pylist())
    return sorted(rows)


def _wait(condition, timeout: float = 60.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.2)
    return condition()


def _gzip_copy(text: bytes, path: Path, seed: int, most: int = 13) -> None:
    """`text` as gzip members of 1 to `most` lines each, at random: member ends off any batch's."""
    rng = random.Random(seed)
    lines = text.splitlines(keepends=True)
    members, at = [], 0
    while at < len(lines):
        n = rng.randint(1, most)
        members.append(sink.gzip_member(b"".join(lines[at:at + n])))
        at += n
    path.write_bytes(b"".join(members))


@needs_server
def test_the_sender_stores_the_rows_of_the_plain_twin_and_resumes_at_a_member(tmp_path, toy_moe, monkeypatch):
    import torch

    monkeypatch.chdir(tmp_path)
    session = tensorquill.init(toy_moe, run_id="gzs", every=10, capture="full", routers={"router": 4}, weights=5,
                               probe=torch.randn(4, 8), probe_every=20, heartbeat_seconds=None)
    optimizer = torch.optim.SGD(toy_moe.parameters(), lr=0.01)
    for step in range(60):
        optimizer.zero_grad()
        toy_moe(torch.randn(16, 8)).pow(2).mean().backward()
        session.log({"loss": float("nan") if step % 7 == 0 else 1.0})
        optimizer.step()
    session.close()
    plain = tmp_path / "tensorquill-out" / "gzs.rank0.jsonl"
    text = plain.read_bytes()
    (tmp_path / "gz").mkdir()
    gz = tmp_path / "gz" / "gzs.rank0.jsonl.gz"
    lines = text.splitlines(keepends=True)
    _gzip_copy(b"".join(lines[:40]), gz, seed=1)
    stores = [tmp_path / "store-plain", tmp_path / "store-gz"]
    servers = [_Listening(tmp_path, store) for store in stores]
    try:
        assert flight.send_file(plain, servers[0].endpoint, "gzs", 0, timeout=60)
        assert flight.send_file(gz, servers[1].endpoint, "gzs", 0, timeout=60)
        assert flight.read_offset(flight.offset_path(gz)) == gz.stat().st_size
        with gz.open("ab") as file:  # more members after the offset: a new sender resumes there
            file.write(sink.gzip_member(b"".join(lines[40:51])) + sink.gzip_member(b"".join(lines[51:])))
        sender = flight.FlightSender(gz, servers[1].endpoint, "gzs", 0)
        assert sender.close(60)
        assert sender.replayed is None, sender.replayed
        assert flight.read_offset(flight.offset_path(gz)) == gz.stat().st_size
    finally:
        for server in servers:
            server.stop()
    plain_rows, gz_rows = _rows(stores[0], "gzs"), _rows(stores[1], "gzs")
    assert len(plain_rows) == len(lines) and plain_rows == gz_rows


@needs_server
def test_the_folder_route_stores_each_conversion_case_alike_from_either_form(tmp_path):
    cases = [c for c in FOLDER_CASES if c["kind"] == "conversion"]
    folders = {"plain": tmp_path / "plain", "gz": tmp_path / "gz"}
    for folder in folders.values():
        folder.mkdir()
    for case in cases:
        line = (bytes.fromhex(case["line_hex"]) if "line_hex" in case else case["line"].encode()) + b"\n"
        (folders["plain"] / f"{case['run_id']}.rank0.jsonl").write_bytes(line)
        (folders["gz"] / f"{case['run_id']}.rank0.jsonl.gz").write_bytes(sink.gzip_member(line))
    stores = {name: tmp_path / f"store-{name}" for name in folders}
    servers = [_Folder(tmp_path, folders[name], stores[name]) for name in folders]
    stored = [c for c in cases if c["row"] is not None and c["row"]["schema_version"] == 2]
    try:
        for name in folders:
            assert _wait(lambda: all(_rows(stores[name], c["run_id"]) for c in stored)), name
    finally:
        for server in servers:
            server.stop()
    assert len(stored) > 10
    for case in cases:
        assert _rows(stores["plain"], case["run_id"]) == _rows(stores["gz"], case["run_id"]), case["name"]


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_both_engines_judge_a_gzip_file_as_its_plain_twin(tmp_path, seed):
    text = next(iter(record_generator.generate(seed).files().values())).encode()
    plain, gz = tmp_path / "run.rank0.jsonl", tmp_path / "gzd" / "run.rank0.jsonl.gz"
    gz.parent.mkdir()
    plain.write_bytes(text)
    _gzip_copy(text, gz, seed)
    one = evidence.build_evidence(plain)
    two = evidence.build_evidence(gz)
    for found in (one, two):
        found.pop("run", None)
        found.pop("source", None)
    assert json.dumps(one, sort_keys=True, default=str) == json.dumps(two, sort_keys=True, default=str)


@needs_server
def test_the_disk_reserve_reason_passes_through_the_folder_route(tmp_path):
    records, store = tmp_path / "records", tmp_path / "store"
    records.mkdir()
    path = records / "gzr.rank0.jsonl.gz"
    lines = b"".join(json.dumps({"schema_version": 1, "run_id": "gzr", "rank": 0, "attempt": 1, "step": s}).encode()
                     + b"\n" for s in range(6))
    path.write_bytes(sink.gzip_member(lines))
    assert sink.write_stop_notice(path, run_id="gzr", rank=0, attempt=1, reason="disk_reserve", step=5)
    server = _Folder(tmp_path, records, store)
    status = store / "runs" / "gzr" / "watchdog.json"

    def stopped():
        try:
            return "disk_reserve" in status.read_text()
        except OSError:
            return False

    try:
        assert _wait(stopped), "the reason never reached the run's status"
    finally:
        server.stop()
    document = json.loads(status.read_text())
    found = json.dumps(document)
    assert '"capture_stopped"' in found and '"disk_reserve"' in found
    run_state = evidence.build_evidence(store / "runs" / "gzr")["run_state"]
    assert run_state["state"] != "healthy" and "disk_reserve" in json.dumps(run_state)


def _train(model, session, steps: int) -> None:
    import torch

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    for step in range(steps):
        optimizer.zero_grad()
        model(torch.randn(16, 8)).pow(2).mean().backward()
        session.log({"train/loss": float(step)})
        optimizer.step()


@needs_server
def test_a_live_gzip_session_streams_every_record_to_the_server(tmp_path, toy_moe, monkeypatch):
    import pyarrow.parquet as pq

    monkeypatch.chdir(tmp_path)
    store = tmp_path / "store"
    server = _Listening(tmp_path, store)
    try:
        session = tensorquill.init(toy_moe, run_id="gzlive", every=10, capture="full", routers={"router": 4},
                                   weights=5, compress="gzip", endpoint=server.endpoint)
        _train(toy_moe, session, 130)
        session.close()
        path = tmp_path / "tensorquill-out" / "gzlive.rank0.jsonl.gz"
        written = tensorquill.load_records(path)
        assert [r["step"] for r in written] == list(range(130))
        # close() returned only after the server confirmed the whole file, to its last member's end.
        assert flight.read_offset(flight.offset_path(path)) == path.stat().st_size
        parts = sorted((store / "runs" / "gzlive" / "rank=0").glob("attempt=*/part-*.parquet"))
        stored = [flight.row_to_record(row) for part in parts for row in pq.read_table(part, partitioning=None).to_pylist()]
        assert stored == written
    finally:
        server.stop()


@needs_server
def test_a_disk_reserve_stop_reaches_the_server_by_the_stream(tmp_path, toy_moe, monkeypatch):
    from tensorquill import capture

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(capture, "_free_bytes", lambda folder: 10 << 30)
    monkeypatch.setattr(capture, "RESERVE_CHECK_SECONDS", 0.0)
    store = tmp_path / "store"
    server = _Listening(tmp_path, store)
    try:
        session = tensorquill.init(toy_moe, run_id="gzres", every=5, routers={"router": 4}, compress="gzip",
                                   endpoint=server.endpoint, heartbeat_seconds=0.5)
        _train(toy_moe, session, 12)
        session.flush()
        monkeypatch.setattr(capture, "_free_bytes", lambda folder: 1)
        with pytest.warns(RuntimeWarning, match="min_free_bytes"):
            assert _wait(lambda: _train(toy_moe, session, 12) or session.writer_error is not None, 30), "no stop"
            _train(toy_moe, session, 1)
        status = store / "runs" / "gzres" / "watchdog.json"
        assert _wait(lambda: status.exists() and "disk_reserve" in status.read_text(), 30), "no stop by heartbeat"
        session.close()
    finally:
        server.stop()
    assert session.writer_error is not None
    assert '"disk_reserve"' in status.read_text()
