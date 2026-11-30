"""The judge's cross-rank object and its bad parts (round 2 of lane 2P, items 1 and 2), in this process against a real
server: a stop or a failure at any point between a run's rank reports and its cross-rank object never leaves the
object lost (the object's `covers` and the start rule, `Judge`'s docstring); an object over the intake's cap is
sent saying the comparison was not made, and the reports still go; a part that cannot be read keeps its rank
waiting at it, alone, while the other rank and the run's object go on, and the rank recovers when the part does.
Skipped without the binary or pyarrow."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import judge as jd

from _judge_harness import BINARY, HAS_BINARY, HAS_PYARROW, judged, serve_env
from _records import differences
from test_judge_worker import _expected_cross, _write

pytestmark = [
    pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed"),
    pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built"),
]

RUN = "two"


class Server:
    """The bare server binary with the judge's intake on, over a records folder, for a judge in this process."""

    def __init__(self, base: Path) -> None:
        self.base, self.records, self.store = base, base / "records", base / "store"
        self.records.mkdir(exist_ok=True)
        self.token = secrets.token_urlsafe(32)
        self.process: subprocess.Popen | None = None
        self.address = ""

    def start(self) -> None:
        env = serve_env(self.base, TENSORQUILL_JUDGE_TOKEN=self.token)
        self.process = subprocess.Popen(
            [str(BINARY), "--records", str(self.records), "--store", str(self.store), "--no-detect", "--http-listen",
             "127.0.0.1:0", "--flush-seconds", "0.2", "--watchdog-seconds", "0.2", "--catalog", "off"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
        for line in iter(self.process.stdout.readline, ""):
            if line.startswith("tensorquill-server http on "):
                self.address = line.split()[-1]
                break
        assert self.address

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            self.process.wait(60)
        if self.process is not None:
            self.process.stdout.close()

    def judge(self, said: list[str] | None = None) -> jd.Judge:
        return jd.Judge(self.store, self.address, self.token, interval=0.2,
                        log=(said.append if said is not None else (lambda line: None)))

    def folder(self, rank: int) -> Path:
        return self.store / "runs" / RUN / f"rank={rank}"

    def stored_through(self, rank: int, last: int) -> bool:
        return any(p.name.endswith(f"-{last:08}.parquet") for p in self.folder(rank).glob("attempt=*/part-*.parquet"))

    def status(self) -> dict:
        try:
            return json.loads((self.store / "runs" / RUN / "watchdog.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}


@pytest.fixture
def server(tmp_path):
    made = Server(tmp_path)
    try:
        yield made
    finally:
        made.stop()


def _wait(done, what: str, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < deadline, f"no {what} within {timeout:g} s"
        time.sleep(0.05)


def _looks(judge: jd.Judge, until, what: str, timeout: float = 60.0, server: Server | None = None) -> None:
    deadline = time.monotonic() + timeout
    while True:
        judge.look()
        if until():
            return
        assert time.monotonic() < deadline, \
            f"no {what} within {timeout:g} s{f': {_object_wrong(server)[:4]}' if server is not None else ''}"
        time.sleep(0.2)


def _plain(steps: int) -> dict[int, list[dict]]:
    """Two ranks whose records change no whole-run fact (no router, no clipping), so that no part is a start-over:
    a loss and a gradient norm, a batch hash that both ranks draw at step 40, and replica observations every ten
    steps that agree but at step 60, where rank 1 drifts."""
    out = {}
    for rank in (0, 1):
        records = []
        for step in range(steps):
            record = {"schema_version": 1, "run_id": RUN, "rank": rank, "attempt": 1, "step": step, "ts": float(step),
                      "loss": 2.0 - step / 1000, "grad_norm": 1.0 + 0.01 * (step % 7),
                      "data": {"batches": 1, "epoch": 0, "data_rank": rank,
                               "batch_hash": "v2:40" if step == 40 else f"v2:{rank}-{step}"}}
            if step % 10 == 0:
                drift = 0.5 if (rank, step) == (1, 60) else 0.0
                record["replica"] = {"v": 1, "launch": "launch-1", "group": [0, 1],
                                     "params": {"w": {"fp": [1.0 + drift, 2.0, 0.25]}}}
            records.append(record)
        out[rank] = records
    return out


def _files(server: Server) -> list[Path]:
    return [server.records / f"{RUN}.rank{rank}.jsonl" for rank in (0, 1)]


def _reports(server: Server) -> dict[str, list]:
    out = {}
    for rank in (0, 1):
        try:
            report = json.loads((server.folder(rank) / "incidents.json").read_text(encoding="utf-8"))
        except OSError:
            continue
        out[str(rank)] = [report["attempt"], report["last_step"]]
    return out


def _object_right(server: Server) -> bool:
    return _object_wrong(server) == []


def _object_wrong(server: Server) -> list[str]:
    """Where the status's cross-rank object is not the Python functions' on the files, or does not cover every
    rank's report."""
    status = server.status()
    expected = _expected_cross(_files(server))
    replica = status.get("replica")
    if not isinstance(replica, dict):
        return ["no replica object"]
    replica = dict(replica)
    covers = replica.pop("covers", None)
    if isinstance(expected["replica"], dict) and "legacy" in expected["replica"]:
        expected["replica"]["legacy"] = sorted(expected["replica"]["legacy"], key=lambda e: (e["step"], e["rank"]))
    found = {"duplicate_batches": status.get("duplicate_batches"), "ranks_compared": status.get("ranks_compared"),
             "replica": replica}
    out = differences(expected, found, "status")
    if covers != _reports(server):
        out.append(f"covers {covers} != the reports' {_reports(server)}")
    return out


def _written(server: Server, steps: int, of: int | None = None) -> None:
    """The first `steps` records of each rank of `_plain(of)` written, and the server started on them."""
    for rank, records in _plain(of or steps).items():
        _write(server.records, RUN, rank, records[:steps])
    server.start()
    _wait(lambda: server.stored_through(0, steps - 1) and server.stored_through(1, steps - 1), "both ranks stored")


def _no_object(status: dict) -> bool:
    return status.get("replica") is None and status.get("duplicate_batches") is None and not status.get("ranks_compared")


def _failing(judge: jd.Judge, which) -> None:
    """Make `judge`'s PUTs whose path `which` names answer 503 without being sent."""
    real = judge.put

    def put(path, body):
        return (503, "busy", "made to fail by the test") if which(path) else real(path, body)

    judge.put = put


@pytest.mark.parametrize("order", ["cross_raises", "cross_refused", "cross_then_no_report", "cross_then_one_report"])
def test_a_stop_anywhere_between_reports_and_object_leaves_the_object_made_at_the_next_start(server, order):
    """The orders of failure of round 2, item 1: the object never made (its making raised, or its PUT failed: the
    status then holds no object while the ranks hold reports), and the object taken while no report or one
    report of two was. A fresh judge (a restart) makes the object again once, and it is then the Python
    functions' and covers each rank's report."""
    _written(server, 120)
    first = server.judge()
    if order == "cross_raises":
        def boom(run, run_folder):
            raise RuntimeError("made to fail by the test")
        first._cross_rank = boom
    elif order == "cross_refused":
        _failing(first, lambda path: path.endswith("/cross-rank"))
    elif order == "cross_then_no_report":
        _failing(first, lambda path: path.endswith("/report"))
    else:
        _failing(first, lambda path: path.endswith("/ranks/1/report"))
    first.look()
    first.look()
    time.sleep(0.6)  # two status writes
    if order in ("cross_raises", "cross_refused"):
        assert judged(server.store, RUN, {0: 119, 1: 119}) and _no_object(server.status())
    second = server.judge()
    _looks(second, lambda: _object_right(server) and judged(server.store, RUN, {0: 119, 1: 119}),
           "the object made again and right", server=server)
    # Made once: a third judge (another restart) finds it covering every report, and reads no part.
    jd.PART_READS = []
    try:
        time.sleep(0.6)
        third = server.judge()
        third.look()
        assert jd.PART_READS == [] and third.dirty == set()
    finally:
        jd.PART_READS = None


def test_an_object_over_the_intake_cap_is_sent_saying_the_comparison_was_not_made(server, monkeypatch):
    _written(server, 60)
    said: list[str] = []
    judge = server.judge(said)
    monkeypatch.setattr(jd, "INTAKE_CAP", 200)
    _looks(judge, lambda: isinstance(server.status().get("replica"), dict)
           and "not_made" in server.status()["replica"], "the object sent without the comparison")
    judge.look()
    assert judged(server.store, RUN, {0: 59, 1: 59})  # the reports went
    lines = [line for line in said if "replica comparison is not sent" in line]
    assert len(lines) == 1 and "over the intake's 200 bytes" in lines[0], said
    status = server.status()
    replica, why = ev._replica_from_status(status)
    assert replica is None and why["code"] == "status_replica_not_made", why
    assert status["ranks_compared"] == [0, 1] and status["duplicate_batches"]["step"] == 40


def _break(part: Path, how: str) -> bytes:
    kept = part.read_bytes()
    if how == "zero_bytes":
        part.write_bytes(b"")
    else:
        part.write_bytes(kept[: len(kept) // 2])
    return kept


@pytest.mark.parametrize("how", ["zero_bytes", "truncated", "deleted", "scalars_only"])
def test_a_bad_part_keeps_its_rank_waiting_while_the_other_rank_and_the_object_go_on(server, how):
    """Round 2, item 2: rank 0's first part after step 59 cannot be read (empty, cut in half, deleted between the
    judge's listing and its reading), or a third rank folder holds only a scalars object. Rank 1 is reported through
    its last step and the run's object is made, covering rank 0 at the part before; rank 0 keeps its judge, tries
    the bad part again at each look and reads no other part again; one line is said; no rebuild is counted. Once
    the part is whole again the rank reads past it."""
    _written(server, 60, of=120)
    said: list[str] = []
    judge = server.judge(said)
    _looks(judge, lambda: _object_right(server), "the first object", server=server)
    more = _plain(120)
    for rank in (0, 1):
        _write(server.records, RUN, rank, more[rank][60:], mode="a")
    _wait(lambda: server.stored_through(0, 119) and server.stored_through(1, 119), "the new steps stored")
    parts = ev._parquet_parts(server.folder(0), 0)
    bad = next(p for p in parts if p.relative_to(server.folder(0)).as_posix() not in judge.ranks[(RUN, 0)].read)
    kept = bad.read_bytes()
    jd.PART_READS = []
    tried: list[str] = []
    real_checked = ev._checked_part

    def checked(path):
        if path == bad:
            tried.append(path.name)
        return real_checked(path)

    ev._checked_part = checked
    try:
        if how in ("zero_bytes", "truncated"):
            _break(bad, how)
        elif how == "deleted":
            real = judge._read
            once = []

            def read(run, rank, part):
                if part == bad and not once:  # gone between the listing and the reading, once
                    once.append(part)
                    bad.unlink()
                return real(run, rank, part)

            judge._read = read
        else:
            extra = server.store / "runs" / RUN / "rank=2" / "attempt=1"
            extra.mkdir(parents=True)
            shutil.copy(bad, extra / "scalars-00000000-00000005.parquet")
        for _ in range(4):
            judge.look()
            time.sleep(0.25)
        state = judge.ranks[(RUN, 0)]
        assert judged(server.store, RUN, {1: 119})
        if how == "scalars_only":
            assert judged(server.store, RUN, {0: 119}) and _object_right(server)
            assert not [line for line in said if "cannot be" in line]
            return
        before = int(bad.name.split("-")[1]) - 1
        report = json.loads((server.folder(0) / "incidents.json").read_text())
        assert report["last_step"] in (before, 119 if how == "deleted" else before), report["last_step"]
        assert state.rebuilds == 0
        lines = [line for line in said if "cannot be read" in line]
        assert len(lines) == 1, said
        _wait(lambda: server.status().get("replica", {}).get("covers", {}).get("1") == [1, 119], "the object covering rank 1")
        reads = [r for r in jd.PART_READS if r["rank"] == 0]
        if how != "deleted":
            assert reads == [], reads  # no part of rank 0 read again
            assert len(tried) >= 4, tried  # the bad part tried at each look
            assert server.status()["replica"]["covers"]["0"] == [1, before]
        # Whole again: the rank reads past it, and a later problem is said again.
        bad.write_bytes(kept)
        _looks(judge, lambda: judged(server.store, RUN, {0: 119, 1: 119}) and _object_right(server),
               "rank 0 past the part")
        # A deleted part that comes back behind parts judged since is a start-over (one rebuild); here it held
        # every new step of the rank, so none came after it.
        assert judge.ranks[(RUN, 0)].rebuilds == 0
        assert ("part", RUN, 0) not in judge._said
    finally:
        jd.PART_READS = None
        ev._checked_part = real_checked


def test_an_object_slower_than_the_interval_is_made_less_often_and_the_reports_go_meanwhile(server, monkeypatch):
    """Round 2, item 4: when making the object took longer than the interval, it is made no more often than every
    ten times that long, and the ranks' reports are not held back by it."""
    _written(server, 60, of=120)
    judge = server.judge()
    made: list[float] = []
    real = jd._object

    def slow(ranks, replica, tolerance):
        time.sleep(0.4)
        made.append(time.monotonic())
        return real(ranks, replica, tolerance)

    monkeypatch.setattr(jd, "_object", slow)
    judge.look()
    assert len(made) == 1 and judge.runs[RUN].next_at > time.monotonic() + 3
    more = _plain(120)
    for rank in (0, 1):
        _write(server.records, RUN, rank, more[rank][60:], mode="a")
    _wait(lambda: server.stored_through(0, 119) and server.stored_through(1, 119), "the new steps stored")
    judge.look()
    assert judged(server.store, RUN, {0: 119, 1: 119})  # the reports went
    assert len(made) == 1 and RUN in judge.dirty  # the object waits its turn
    _wait(lambda: time.monotonic() >= judge.runs[RUN].next_at, "the object's turn", timeout=30)
    judge.look()
    assert len(made) == 2 and RUN not in judge.dirty
    _wait(lambda: _object_right(server), "the object covering the new steps")


def test_an_error_while_the_evidence_is_built_is_said_once_and_tried_at_the_next_look(server, monkeypatch):
    """Round 2, item 5: an error while a report's evidence is built does not stop the judge (`RankJudge` raises it
    at that call only): one line a rank, no rebuild, and the report goes at the first look that builds it."""
    _written(server, 60)
    said: list[str] = []
    judge = server.judge(said)
    real = ev.RankJudge.evidence
    failing = [4]

    def evidence(self):
        if failing[0] > 0:
            failing[0] -= 1
            raise RuntimeError("made to fail by the test")
        return real(self)

    monkeypatch.setattr(ev.RankJudge, "evidence", evidence)
    judge.look()
    judge.look()
    assert not judged(server.store, RUN, {0: 59})
    lines = [line for line in said if "evidence could not be built" in line]
    assert len(lines) == 2, said  # one a rank, though each failed twice
    judge.look()
    assert judged(server.store, RUN, {0: 59, 1: 59})
    assert [judge.ranks[(RUN, rank)].rebuilds for rank in (0, 1)] == [0, 0]


def test_a_report_ahead_of_the_store_is_said_once_tried_at_the_next_look_and_never_rebuilds(server, monkeypatch):
    """Round 2, item 6: a report made from a part list holding a part the server does not hold yet (the listing
    raced the store) is `409 report_ahead_of_store`: one line, the report tried again at the next look, no rebuild."""
    _written(server, 60)
    said: list[str] = []
    judge = server.judge(said)
    real = jd._newest_of

    def ahead(folder, names):
        found = real(folder, names)
        return (found[0], found[1] + 5) if found is not None and folder.name == "rank=0" else found

    monkeypatch.setattr(jd, "_newest_of", ahead)
    judge.look()
    judge.look()
    assert not judged(server.store, RUN, {0: 59}) and judged(server.store, RUN, {1: 59})
    lines = [line for line in said if "report_ahead_of_store" in line]
    assert len(lines) == 1, said
    assert judge.ranks[(RUN, 0)].pending and judge.ranks[(RUN, 0)].rebuilds == 0
    monkeypatch.setattr(jd, "_newest_of", real)
    judge.look()
    assert judged(server.store, RUN, {0: 59}) and judge.ranks[(RUN, 0)].rebuilds == 0
    assert ("put", RUN, 0) not in judge._said
