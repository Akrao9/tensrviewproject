"""The judge's cross-rank object and its bad parts, in this process against a real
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
import sys
import time
from pathlib import Path

import pytest

import tensorquill
from tensorquill import evidence as ev
from tensorquill import judge as jd

from _judge_harness import BINARY, HAS_BINARY, HAS_PYARROW, judged, processes, serve_env, stored_rows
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
            [str(BINARY), "--records", str(self.records), "--store", str(self.store), "--http-listen",
             "127.0.0.1:0", "--flush-seconds", "0.2", "--watchdog-seconds", "0.2", "--catalog", "off",
             f"--exit-with-parent={os.getpid()}"],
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

    def judge(self, said: list[str] | None = None, **options) -> jd.Judge:
        return jd.Judge(self.store, self.address, self.token, interval=0.2,
                        log=(said.append if said is not None else (lambda line: None)), **options)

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


_STARTS_A_SERVER = """
import sys, time
from pathlib import Path
import test_judge_cross_and_bad_parts as here
made = here.Server(Path(sys.argv[1]))
made.start()
print(made.process.pid, flush=True)
time.sleep(600)
"""


def test_the_server_this_file_starts_stops_when_the_process_that_started_it_is_killed(tmp_path):
    """A pytest killed while it ran this file left its servers running for hours with parent 1 (AUDIT.md D, observed
    Dec 5, 2026), since `stop` never ran. `Server.start` passes --exit-with-parent, as `serve` does, so a SIGKILL of
    the process that started the server stops the server within seconds."""
    tests = Path(__file__).resolve().parent
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tests.parent / "src"), str(tests)])}
    child = subprocess.Popen([sys.executable, "-c", _STARTS_A_SERVER, str(tmp_path)], stdout=subprocess.PIPE,
                             text=True, env=env, cwd=tests)
    pid = 0
    try:
        pid = int(child.stdout.readline())
        child.send_signal(signal.SIGKILL)
        child.wait(30)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if not any(found == pid and not state.startswith("Z") for found, _, state, _ in processes()):
                return
            time.sleep(0.05)
        raise AssertionError(f"the server {pid} outlived the process that started it")
    finally:
        child.kill()
        child.wait(30)
        child.stdout.close()
        if pid:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def _wait(done, what, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < deadline, f"no {what() if callable(what) else what} within {timeout:g} s"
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


def _plain(steps: int, drift: float = 0.5) -> dict[int, list[dict]]:
    """Two ranks whose records change no whole-run fact (no router, no clipping), so that no part is a start-over:
    a loss and a gradient norm, a batch hash that both ranks draw at step 40, and replica observations every ten
    steps that agree but at step 60, where rank 1 is off by `drift`."""
    out = {}
    for rank in (0, 1):
        records = []
        for step in range(steps):
            record = {"schema_version": 1, "run_id": RUN, "rank": rank, "attempt": 1, "step": step, "ts": float(step),
                      "loss": 2.0 - step / 1000, "grad_norm": 1.0 + 0.01 * (step % 7),
                      "data": {"batches": 1, "epoch": 0, "data_rank": rank,
                               "batch_hash": "v2:40" if step == 40 else f"v2:{rank}-{step}"}}
            if step % 10 == 0:
                off = drift if (rank, step) == (1, 60) else 0.0
                record["replica"] = {"v": 1, "launch": "launch-1", "group": [0, 1],
                                     "params": {"w": {"fp": [1.0 + off, 2.0, 0.25]}}}
            records.append(record)
        out[rank] = records
    return out


def _files(server: Server) -> list[Path]:
    return sorted(server.records.glob(f"{RUN}.rank*.jsonl"))


def _reports(server: Server) -> dict[str, list]:
    out = {}
    for folder in sorted((server.store / "runs" / RUN).glob("rank=*")):
        try:
            report = json.loads((folder / "incidents.json").read_text(encoding="utf-8"))
        except OSError:
            continue
        out[str(report["rank"])] = [report["attempt"], report["last_step"]]
    return out


def _object_right(server: Server, tolerance: float = ev.DRIFT_TOLERANCE) -> bool:
    return _object_wrong(server, tolerance) == []


def _object_wrong(server: Server, tolerance: float = ev.DRIFT_TOLERANCE) -> list[str]:
    """Where the status's cross-rank object is not the Python functions' on the files (with this drift tolerance),
    or does not cover every rank's report."""
    status = server.status()
    expected = _expected_cross(_files(server))
    if tolerance != ev.DRIFT_TOLERANCE:
        records = [r for path in _files(server) for r in tensorquill.load_records(path, all_attempts=True)]
        expected["replica"] = ev._replica_object(ev.compare_replicas(records, tolerance=tolerance), tolerance)
    replica = status.get("replica")
    if not isinstance(replica, dict):
        return ["no replica object"]
    replica = dict(replica)
    covers = replica.pop("covers", None)
    replica.pop("made_with", None)
    replica.pop("waiting", None)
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
    """The orders of failure between the reports and the object: the object never made (its making raised, or its PUT failed: the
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


@pytest.mark.parametrize("how", ["zero_bytes", "truncated", "deleted", "directory", "scalars_only"])
def test_a_bad_part_keeps_its_rank_waiting_while_the_other_rank_and_the_object_go_on(server, how):
    """Rank 0's first part after step 59 cannot be read (empty, cut in half, deleted between the
    judge's listing and its reading, a folder in its place), or a third rank folder holds only a
    scalars object. Rank 1 is reported through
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
    real_checked = jd._read_records

    def checked(path):
        if path == bad:
            tried.append(path.name)
        return real_checked(path)

    jd._read_records = checked
    try:
        if how in ("zero_bytes", "truncated"):
            _break(bad, how)
        elif how == "directory":  # read by pyarrow as no record at all, were it read
            bad.unlink()
            bad.mkdir()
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
            assert len(tried) >= (0 if how == "directory" else 4), tried  # the bad part tried at each look
            replica = server.status()["replica"]
            assert replica["covers"]["0"] == [1, before]
            # Where a reader sees it: the object names the part the rank waits at (the line names it too).
            assert replica["waiting"] == {"0": bad.relative_to(server.folder(0)).as_posix()}
            assert bad.relative_to(server.folder(0)).as_posix() in lines[0]
        # Whole again: the rank reads past it, and a later problem is said again.
        if how == "directory":
            bad.rmdir()
        bad.write_bytes(kept)
        _looks(judge, lambda: judged(server.store, RUN, {0: 119, 1: 119}) and _object_right(server),
               "rank 0 past the part")
        # A deleted part that comes back behind parts judged since is a start-over (one rebuild); here it held
        # every new step of the rank, so none came after it.
        assert judge.ranks[(RUN, 0)].rebuilds == 0
        assert ("part", RUN, 0) not in judge._said
        assert "waiting" not in server.status()["replica"]
    finally:
        jd.PART_READS = None
        jd._read_records = real_checked


def test_an_object_slower_than_the_interval_is_made_less_often_and_the_reports_go_meanwhile(server, monkeypatch):
    """When making the object took longer than the interval, it is made no more often than every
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
    """An error while a report's evidence is built does not stop the judge (`RankJudge` raises it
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
    """A report made from a part list holding a part the server does not hold yet (the listing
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


def _report_tolerance(server: Server, rank: int):
    try:
        return json.loads((server.folder(rank) / "incidents.json").read_text())["thresholds"]["drift_tolerance"]
    except (OSError, ValueError, KeyError):
        return None


@pytest.mark.parametrize("first,then", [(0.01, 1e-6), (1e-6, 0.01)])
def test_a_change_of_drift_tolerance_makes_the_object_again_though_its_covers_still_match(server, first, then):
    """A change of drift tolerance, in this process: rank 1 is off by 1e-3 at step 60. A judge at
    `first` hands over the object; a judge at `then` hands over both reports and stops before the object (its PUT
    fails, as a stop would leave it); a judge at `then` started after it finds the reports current and the object's
    `covers` matching, and makes the object again because it was made with another tolerance (`made_with`). It is
    then `compare_replicas`' at `then`: one drift at 1e-6, none at 0.01."""
    for rank, records in _plain(120, drift=1e-3).items():
        _write(server.records, RUN, rank, records)
    server.start()
    _wait(lambda: server.stored_through(0, 119) and server.stored_through(1, 119), "both ranks stored")
    one = server.judge(thresholds={"drift_tolerance": first})
    _looks(one, lambda: _object_right(server, first), "the first object", server=server)
    two = server.judge(thresholds={"drift_tolerance": then})
    _failing(two, lambda path: path.endswith("/cross-rank"))
    _looks(two, lambda: _report_tolerance(server, 0) == then and _report_tolerance(server, 1) == then,
           "both reports at the new tolerance")
    time.sleep(0.6)
    assert server.status()["replica"]["tolerance"] == first  # the object left behind
    three = server.judge(thresholds={"drift_tolerance": then})
    _looks(three, lambda: _object_right(server, then), "the object made again at the new tolerance", server=server)
    replica = server.status()["replica"]
    assert replica["made_with"]["drift_tolerance"] == then
    assert len([i for i in replica["replica_drift"] if i["source"] == "replica"]) == (1 if then < 1e-3 else 0)


def test_a_413_sends_the_object_again_without_the_comparison_saying_so(server, monkeypatch):
    """The intake answering 413 to the object (forced here) makes the judge send it again without
    the comparison, `not_made` saying why; the status holds that, and the status reader names it."""
    _written(server, 60)
    said: list[str] = []
    judge = server.judge(said)
    real = judge.put
    answered: list[str] = []

    def put(path, body):
        if path.endswith("/cross-rank") and not answered:
            answered.append(path)
            return 413, "too_large", "made too large by the test"
        return real(path, body)

    judge.put = put
    _looks(judge, lambda: "not_made" in (server.status().get("replica") or {}), "the object without the comparison")
    status = server.status()
    assert status["replica"]["not_made"] == "the intake refused its size (made too large by the test)"
    replica, why = ev._replica_from_status(status)
    assert replica is None and why["code"] == "status_replica_not_made"
    assert len([line for line in said if "replica comparison is not sent" in line]) == 1


def test_a_part_that_comes_between_a_rebuilds_two_readings_is_read_at_the_next_look(server):
    """`rebuild` lists the parts once, before `feed_all`'s first reading. A part that appears
    between the two readings (put back here while the first reads) is in neither: the rebuild judges what was
    listed, and the next look feeds the part forward. Re-listing at each reading would put it in the second only,
    and `feed_all` refuses a second reading that differs from the first."""
    _written(server, 60, of=120)
    more = _plain(120)
    for rank in (0, 1):
        _write(server.records, RUN, rank, more[rank][60:], mode="a")
    _wait(lambda: server.stored_through(0, 119) and server.stored_through(1, 119), "the second parts stored")
    said: list[str] = []
    judge = server.judge(said)
    _looks(judge, lambda: judged(server.store, RUN, {0: 119, 1: 119}), "both ranks judged")
    folder = server.folder(0)
    parts = ev._parquet_parts(folder, 0)
    assert len(parts) >= 2
    last = parts[-1]
    aside = server.base / "aside.parquet"
    shutil.move(last, aside)
    state = judge.ranks[(RUN, 0)]
    real = judge._read

    def read(run, rank, part):
        if aside.exists():
            shutil.move(aside, last)  # back between the two readings
        return real(run, rank, part)

    judge._read = read
    judge.rebuild(RUN, 0, folder, state)
    judge._read = real
    name = last.relative_to(folder).as_posix()
    assert state.judge is not None and name not in state.read, said
    assert getattr(state.judge, "count", None) == sum(1 for part in parts[:-1] for _ in ev._read_part(part))
    judge.look()
    assert name in state.read and judged(server.store, RUN, {0: 119})
    assert state.rebuilds == 1  # the one asked for here; the part came forward


def test_reads_do_not_grow_with_the_looks_when_a_trailing_rank_sends_only_gathered_spreads(server):
    """Ranks 0 and 1 observe every ten steps; rank 2 comes later with
    gathered spreads scoped to their group and no observation, for steps already final. Each spread makes that
    step's share again from what was kept, so a look reads only the new parts, however many looks there were;
    the object is the Python functions' on the files at every look."""
    for rank, records in _plain(200).items():
        _write(server.records, RUN, rank, records)

    def spread_rows(start, stop):
        return [{"schema_version": 1, "run_id": RUN, "rank": 2, "attempt": 1, "step": step, "ts": float(step),
                 "loss": 1.0,
                 **({"replica_spread": {"w": [1.0, 0.0] if step == 60 else [0.0, 0.0]},
                     "replica_spread_scope": {"launch": "launch-1", "group": [0, 1]}} if step % 10 == 0 else {})}
                for step in range(start, stop)]

    _write(server.records, RUN, 2, spread_rows(0, 20))
    server.start()
    _wait(lambda: server.stored_through(0, 199) and server.stored_through(1, 199) and server.stored_through(2, 19),
          "the ranks stored")
    judge = server.judge()
    _looks(judge, lambda: _object_right(server), "the first object", server=server)
    jd.PART_READS = []
    reads: list[int] = []
    try:
        for start in range(20, 200, 20):
            _write(server.records, RUN, 2, spread_rows(start, start + 20), mode="a")
            _wait(lambda: server.stored_through(2, start + 19), "rank 2's new steps stored")
            before = len(jd.PART_READS)
            _looks(judge, lambda: _object_right(server), f"the object through rank 2's step {start + 19}", server=server)
            reads.append(len(jd.PART_READS) - before)
            assert not judge.runs[RUN].replica.spoiled
    finally:
        jd.PART_READS = None
    assert max(reads) <= 3, reads  # rank 2's new part (rarely two), never every rank's


def _resumed(first: int, resume_at: int, last: int, second_launch: str, every: int) -> dict[int, list[dict]]:
    """Two ranks: attempt 1 under launch L1 at steps 0 .. `first` - 1, then attempt 2, under `second_launch`, from step
    `resume_at` to `last` - 1; a replica observation every `every` steps (group [0, 1]), rank 1 off at step 6 of
    attempt 2, and a batch hash of each rank's own."""
    out = {}
    for rank in (0, 1):
        records = []
        for attempt, launch, steps in ((1, "L1", range(first)), (2, second_launch, range(resume_at, last))):
            for step in steps:
                record = {"schema_version": 1, "run_id": RUN, "rank": rank, "attempt": attempt, "step": step,
                          "ts": float(attempt * 10_000 + step), "loss": 1.0, "grad_norm": 1.0 + 0.01 * (step % 7),
                          "data": {"batches": 1, "epoch": 0, "data_rank": rank, "batch_hash": f"v2:{rank}-{attempt}-{step}"}}
                if step % every == 0:
                    off = 0.5 if (rank, attempt, step) == (1, 2, resume_at + 6 - (resume_at + 6) % every) else 0.0
                    record["replica"] = {"v": 1, "launch": launch, "group": [0, 1],
                                         "params": {"w": {"fp": [1.0 + off, 2.0, 0.25]}}}
                records.append(record)
        out[rank] = records
    return out


@pytest.mark.parametrize("second_launch", ["L2", "L1"])
@pytest.mark.parametrize("case", ["80 steps", "400 steps", "10 steps from 0"])
def test_a_resume_with_a_rank_one_part_behind_makes_no_remake_and_sends_the_object_at_every_look(server, case,
                                                                                                    second_launch):
    """Three resumes, under a new launch (L2) and under the same one (L1): attempt 1,
    then attempt 2 back at an earlier step, written a part at a time with one rank a part behind the other. The
    trailing rank's attempt-1 steps never make it past the new launch's steps: no remake, every look at which a
    rank got rows sends the object, once its turn has come (an object slower to make than the interval waits ten
    times as long, which a loaded machine meets), and the object is the Python functions' on the files at every look;
    a look reads its new parts, and the whole rank twice when a resume makes it a start-over."""
    first, resume_at, last, every, chunk, lead = {
        "80 steps": (80, 40, 120, 10, 10, 0),
        "400 steps": (400, 200, 440, 10, 40, 0),
        "10 steps from 0": (10, 0, 10, 2, 2, 0),
    }[case]
    records = _resumed(first, resume_at, last, second_launch, every)
    chunks = {rank: [own[i:i + chunk] for i in range(0, len(own), chunk)] for rank, own in records.items()}
    looks = len(chunks[0]) + 1
    for rank in (0, 1):
        (server.records / f"{RUN}.rank{rank}.jsonl").write_text("", encoding="utf-8")
    server.start()
    judge = server.judge()
    puts: list[str] = []
    real = judge.put

    def put(path, body):
        if path.endswith("/cross-rank"):
            puts.append(path)
        return real(path, body)

    judge.put = put
    written = {0: 0, 1: 0}
    jd.PART_READS = []
    reads: list[tuple[int, int]] = []
    try:
        for look in range(looks):
            for rank in (0, 1):
                upto = look + 1 if rank == lead else look  # the other rank a part behind
                for index in range(written[rank], min(upto, len(chunks[rank]))):
                    _write(server.records, RUN, rank, chunks[rank][index], mode="a")
                written[rank] = min(upto, len(chunks[rank]))
            wanted = {rank: sum(len(c) for c in chunks[rank][:written[rank]]) for rank in (0, 1)}
            _wait(lambda: all(_stored(server, rank) == wanted[rank] for rank in (0, 1)), "the written rows stored")
            held = judge.runs.get(RUN)
            if held is not None:
                # An object that took longer than the judge's interval to make is made no sooner than ten times that
                # long after (test_an_object_slower_than_the_interval_is_made_less_often_and_the_reports_go_meanwhile):
                # a look before then sends none, whatever came. Each look here is one at which the object's turn came.
                _wait(lambda: time.monotonic() >= held.next_at, "the object's turn", timeout=30)
            before_puts, before_reads = len(puts), len(jd.PART_READS)
            rebuilds = sum(judge.ranks[(RUN, r)].rebuilds for r in (0, 1) if (RUN, r) in judge.ranks)
            judge.look()
            got_rows = bool(len(jd.PART_READS) - before_reads)
            assert judge.runs.get(RUN) is None or judge.runs[RUN].remakes == 0, f"look {look}: a remake"
            if got_rows:
                assert len(puts) > before_puts, f"look {look}: rows came and no object was sent"
                assert _object_right(server) or not _wait_right(server), f"look {look}: {_object_wrong(server)[:4]}"
            rebuilt = sum(judge.ranks[(RUN, r)].rebuilds for r in (0, 1) if (RUN, r) in judge.ranks) - rebuilds
            reads.append((len(jd.PART_READS) - before_reads, rebuilt))
    finally:
        jd.PART_READS = None
    parts = max(len(ev._parquet_parts(server.folder(rank), rank)) for rank in (0, 1))
    for count, rebuilt in reads:
        assert count <= 2 + rebuilt * 2 * parts, reads  # its new parts, and a start-over's two readings of a rank
    assert sum(1 for count, rebuilt in reads if rebuilt) <= 2, reads


def _stored(server: Server, rank: int) -> int:
    return len(stored_rows(server.store, RUN, rank)) if server.folder(rank).exists() else 0


def _wait_right(server: Server, timeout: float = 10.0) -> bool:
    """Whether the status, rewritten a moment after the PUT, comes to hold the right object: False when it does."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _object_right(server):
            return False
        time.sleep(0.05)
    return True


def test_a_remake_that_waits_says_so_in_the_status_and_its_wait_falls_back(server, monkeypatch):
    """While a remake waits its turn, the last object taken whole is sent again with
    `remake_pending: true` beside its honest `covers`; and the count of remakes in a row, which sets the wait, falls
    back to one once 64 looks pass with none."""
    _written(server, 60, of=120)
    judge = server.judge()
    _looks(judge, lambda: _object_right(server), "the first object", server=server)
    held = judge.runs[RUN]
    held.replica.spoiled = True
    held.remakes, held.remake_look, held.last_remake = 6, judge.looks + 50, judge.looks
    more = _plain(120)
    _write(server.records, RUN, 0, more[0][60:], mode="a")
    _wait(lambda: server.stored_through(0, 119), "rank 0's new steps stored")
    judge.look()
    _wait(lambda: (server.status().get("replica") or {}).get("remake_pending") is True, "the status saying a remake waits")
    replica = server.status()["replica"]
    assert replica["covers"] == {"0": [1, 59], "1": [1, 59]}  # honest: what the object covers
    assert RUN in judge.dirty
    # What a reader says: the all-ranks view names it, and so does its text.
    view = ev.all_ranks_evidence(server.store / "runs" / RUN)
    assert view["replica_note"]["code"] == "status_replica_remake_pending"
    assert "rank 0 step 59 of attempt 1" in view["replica_note"]["detail"]
    assert ("The ranks' replica comparison is being made again from every rank's parts; the one shown is the last"
            " made, through rank 0 step 59 of attempt 1, rank 1 step 59 of attempt 1.") in ev._all_ranks_summary(view)
    judge.looks = held.remake_look + 70  # 64 looks and more with no remake since the last
    judge.look()
    assert judge.runs[RUN].remakes == 1 and judge.runs[RUN].remake_look == judge.looks  # one look after this one
    _wait(lambda: "remake_pending" not in (server.status().get("replica") or {}) and _object_right(server),
          "the object made again, without the mark")


def _fifo_in_place(server: Server, rank: int, name: str) -> Path:
    path = server.folder(rank) / "attempt=1" / name
    os.mkfifo(path)
    return path


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFO on this system")
def test_a_fifo_in_a_parts_place_never_blocks_a_rebuild_or_a_rank_read_for_the_object(server):
    """A FIFO named as a part. A rebuild (its footer read) and the read of a rank left alone at the
    start, for its run's object, each return at once with the one line, and the rank waits at it."""
    import threading

    _written(server, 60, of=120)
    said: list[str] = []
    judge = server.judge(said)
    _looks(judge, lambda: judged(server.store, RUN, {0: 59, 1: 59}) and _object_right(server), "both judged",
           server=server)
    fifo = _fifo_in_place(server, 0, "part-00000060-00000069.parquet")
    state = judge.ranks[(RUN, 0)]
    done = threading.Event()
    threading.Thread(target=lambda: (judge.rebuild(RUN, 0, server.folder(0), state), done.set()), daemon=True).start()
    assert done.wait(10), "the rebuild blocked on the FIFO"
    assert state.waits_at == "attempt=1/part-00000060-00000069.parquet"
    assert len([line for line in said if "is not a regular file" in line]) == 1, said
    # The skipped rank: a judge started afresh leaves rank 0 alone (its report is current: the FIFO's name is
    # before its newest part's), and reads it for the object when rank 1 grows.
    fifo.unlink()
    early = _fifo_in_place(server, 0, "part-00000010-00000011.parquet")
    time.sleep(0.6)
    said2: list[str] = []
    fresh = server.judge(said2)
    fresh.look()
    assert fresh.ranks[(RUN, 0)].skipped is not None
    more = _plain(120)
    _write(server.records, RUN, 1, more[1][60:], mode="a")
    _wait(lambda: server.stored_through(1, 119), "rank 1's new steps stored")
    finished = threading.Event()
    threading.Thread(target=lambda: (fresh.look(), finished.set()), daemon=True).start()
    assert finished.wait(20), "the look blocked on the FIFO"
    assert fresh.ranks[(RUN, 0)].waits_at == "attempt=1/part-00000010-00000011.parquet"
    assert len([line for line in said2 if "is not a regular file" in line]) == 1, said2
    early.unlink()


def _two_attempts(first: int, resume_at: int, last: int, launches: dict, every: int = 2) -> dict[int, list[dict]]:
    """Two ranks, attempt 1 at steps 0 .. first - 1 and attempt 2 from resume_at to last - 1. `launches` gives for each
    (rank, attempt) the launch its observations name: a launch, None for observations that name none, or "silent"
    for an attempt that observes nothing."""
    out = {}
    for rank in (0, 1):
        records = []
        for attempt, steps in ((1, range(first)), (2, range(resume_at, last))):
            launch = launches[(rank, attempt)]
            for step in steps:
                record = {"schema_version": 1, "run_id": RUN, "rank": rank, "attempt": attempt, "step": step,
                          "ts": float(attempt * 10_000 + step), "loss": 1.0, "grad_norm": 1.0}
                if step % every == 0 and launch != "silent":
                    observation = {"v": 1, "group": [0, 1], "params": {"w": {"fp": [1.0, 2.0, 0.25]}}}
                    if launch is not None:
                        observation["launch"] = launch
                    record["replica"] = observation
                records.append(record)
        out[rank] = records
    return out


def _run_part_by_part(server: Server, records: dict[int, list[dict]], chunk: int, lead: int) -> jd.Judge:
    """Write the ranks' records a part at a time, the rank `lead` a part ahead, judging after each; at every look the
    object is the functions' on the files and no remake was made. Returns the judge."""
    chunks = {rank: [own[i:i + chunk] for i in range(0, len(own), chunk)] for rank, own in records.items()}
    for rank in (0, 1):
        (server.records / f"{RUN}.rank{rank}.jsonl").write_text("", encoding="utf-8")
    server.start()
    judge = server.judge()
    written = {0: 0, 1: 0}
    for look in range(len(chunks[0]) + 1):
        for rank in (0, 1):
            upto = min(look + 1 if rank == lead else look, len(chunks[rank]))
            for index in range(written[rank], upto):
                _write(server.records, RUN, rank, chunks[rank][index], mode="a")
            written[rank] = upto
        wanted = {rank: sum(len(c) for c in chunks[rank][:written[rank]]) for rank in (0, 1)}
        _wait(lambda: all(_stored(server, rank) == wanted[rank] for rank in (0, 1)), "the written rows stored")
        judge.look()
        assert judge.runs.get(RUN) is None or judge.runs[RUN].remakes == 0, f"look {look}: a remake"
        assert judge.runs.get(RUN) is None or not judge.runs[RUN].replica.spoiled, f"look {look}: spoiled"
        if any(wanted.values()):
            assert not _wait_right(server), f"look {look}: {_object_wrong(server)[:4]}"
    return judge


@pytest.mark.parametrize("shape", ["A no launch then L2", "B silent L1 then L2", "C rank 0 silent then leading"])
def test_a_rank_that_never_named_a_launch_is_not_past_it_too_early(server, shape):
    """Three shapes in which a step went final too early: (A) attempt 1's observations name no launch, then attempt
    2 under L2 from step 0; (B) attempt 1 under L1 observes nothing, then attempt 2 under L2 from step 0; (C) rank 0
    observes nothing in attempt 1 and leads into L2 while rank 1 is still under L1, so that L2 reaches the
    comparison first. A rank none of whose attempts named a launch is past it only once it ends or observes under a
    launch its ranks' attempts give as later: no remake, and the object is the functions' on the files at every look."""
    launches = {
        "A no launch then L2": {(0, 1): None, (1, 1): None, (0, 2): "L2", (1, 2): "L2"},
        "B silent L1 then L2": {(0, 1): "silent", (1, 1): "silent", (0, 2): "L2", (1, 2): "L2"},
        "C rank 0 silent then leading": {(0, 1): "silent", (1, 1): "L1", (0, 2): "L2", (1, 2): "L2"},
    }[shape]
    _run_part_by_part(server, _two_attempts(10, 0, 10, launches), chunk=2, lead=0)


@pytest.mark.parametrize("wait", [0.0, 10.0])
def test_a_run_whose_ranks_all_ended_holds_no_step_after_the_look_that_follows(server, wait):
    """Rank 1 observes nothing, so every step of ranks 0 and 1's group [0, 1] waits for it while the run goes on. The
    end markers come as a session's close writes them: by a rename beside the records files, which do not change,
    right after the judge's look or `wait` seconds after it, the server idle. Once the status says both ranks
    finished, the next look makes the object once more and lets the run's comparison go: no step is held."""
    records = _two_attempts(40, 40, 40, {(0, 1): "L1", (1, 1): "silent", (0, 2): "L1", (1, 2): "silent"})
    paths = {rank: _write(server.records, RUN, rank, own) for rank, own in records.items()}
    server.start()
    _wait(lambda: server.stored_through(0, 39) and server.stored_through(1, 39), "both ranks stored")
    judge = server.judge()
    _looks(judge, lambda: _object_right(server), "the object", server=server)
    held = [key for key in judge.runs[RUN].replica.cells if key not in judge.runs[RUN].replica.final]
    assert held, "rank 1's steps were not waited for: the test would not bite"
    time.sleep(wait)
    for rank, path in paths.items():
        marker = {"marker": "tensorquill_run_end", "version": 1, "run_id": RUN, "rank": rank, "attempt": 1,
                  "closed_at": 0.0, "records_bytes": path.stat().st_size, "outcome": "closed"}
        scratch = server.records / f".{RUN}.rank{rank}.end.json.tmp"
        scratch.write_text(json.dumps(marker), encoding="utf-8")
        os.replace(scratch, server.records / f"{RUN}.rank{rank}.end.json")
    _wait(lambda: {e.get("state") for e in server.status().get("ranks", ())} == {"finished"},
          lambda: f"both ranks finished ({[(e.get('rank'), e.get('state')) for e in server.status().get('ranks', ())]})",
          timeout=15.0)
    judge.look()
    assert RUN not in judge.runs  # let go: no step held
    assert _object_right(server)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFO on this system")
def test_a_fifo_put_in_after_the_check_never_blocks_the_read(server, monkeypatch):
    """A FIFO in a part's place that the check before the open misses (patched here to let it through): the read
    opens the part itself, without waiting, and looks at what it opened before pyarrow reads it, so the look
    returns at once with the one line and the rank waits at the part."""
    import threading

    _written(server, 60, of=120)
    said: list[str] = []
    judge = server.judge(said)
    _looks(judge, lambda: judged(server.store, RUN, {0: 59, 1: 59}), "both judged")
    attempt = next(server.folder(0).glob("attempt=*"))
    os.mkfifo(attempt / "part-00000060-00000069.parquet")
    monkeypatch.setattr(jd, "_regular", lambda part: None)
    done = threading.Event()
    threading.Thread(target=lambda: (judge.look(), done.set()), daemon=True).start()
    assert done.wait(20), "the read blocked on the FIFO"
    assert judge.ranks[(RUN, 0)].waits_at == f"{attempt.name}/part-00000060-00000069.parquet"
    assert len([line for line in said if "is not a regular file" in line]) == 1, said


def test_a_run_let_go_keeps_no_judge_reads_nothing_more_and_is_judged_from_its_first_part_when_it_comes_back(tmp_path):
    """A finished run let go (its ranks ended, its last object handed over) keeps no rank's judge or `RankCross` and
    no line said for it, so that a long `serve` does not hold every finished run; the looks after read no part of it
    and send nothing; and a part added later (a new attempt) has its rank judged from its first part and the run's
    object made again from every rank, each the same as a judge that never let the run go makes them. A store written
    here and the intake's answers made up: no server is needed."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from tensorquill.flight import records_to_batch

    store = tmp_path / "store"
    run_folder = store / "runs" / RUN
    records = _plain(50)

    def part(rank: int, attempt: int, rows: list[dict]) -> None:
        folder = run_folder / f"rank={rank}" / f"attempt={attempt}"
        folder.mkdir(parents=True, exist_ok=True)
        name = f"part-{rows[0]['step']:08}-{rows[-1]['step']:08}.parquet"
        pq.write_table(pa.Table.from_batches([records_to_batch(rows)]), folder / name)

    for rank in (0, 1):
        part(rank, 1, records[rank][:40])
    (run_folder / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "run_id": RUN, "summary": "finished", "missing_ranks": [],
        "ranks": [{"rank": rank, "attempt": 1, "state": "finished", "last_step": 39} for rank in (0, 1)]}))

    def made_up(said: list[str]) -> tuple[jd.Judge, list[tuple[str, dict]]]:
        judge = jd.Judge(store, "127.0.0.1:1", "token", log=said.append)
        puts: list[tuple[str, dict]] = []
        judge.put = lambda path, body: (puts.append((path, json.loads(body))), (204, "", ""))[1]
        return judge, puts

    said: list[str] = []
    judge, puts = made_up(said)
    judge._say(("cross", RUN), "a line said for the run")
    jd.PART_READS = []
    try:
        judge.look()
        judge.look()
        assert RUN not in judge.runs and len(puts) == 3  # two reports and the object, then let go
        for rank in (0, 1):
            state = judge.ranks[(RUN, rank)]
            assert state.judge is None and state.cross is None and state.skipped == {"attempt=1/part-00000000-00000039.parquet"}
        assert not [key for key in judge._said if isinstance(key, tuple) and RUN in key]
        del puts[:], jd.PART_READS[:]
        for _ in range(3):
            judge.look()
        assert puts == [] and jd.PART_READS == []

        part(0, 2, [{**row, "attempt": 2} for row in records[0][40:]])
        judge.look()
        read = {(r["rank"], r["part"]) for r in jd.PART_READS}
        assert read == {(0, "part-00000000-00000039.parquet"), (0, "part-00000040-00000049.parquet"),
                        (1, "part-00000000-00000039.parquet")}
        fresh, fresh_puts = made_up([])
        fresh.look()
        assert sorted(puts, key=lambda put: put[0]) == [p for p in sorted(fresh_puts, key=lambda put: put[0])
                                                        if p[0] != f"/v1/judge/runs/{RUN}/ranks/1/report"]
        assert puts and puts[0][1]["attempt"] == 2 and puts[0][1]["last_step"] == 49 and puts[0][1]["steps"] == 50
    finally:
        jd.PART_READS = None
