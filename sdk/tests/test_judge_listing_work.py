"""The work a judge's look does over a store of finished runs, counted: a rank whose parts are all read or left
alone is listed and its part names compared, and no part of it is ordered, no `attempts.json` read and no part
opened; a new part is ordered alone, in the order the store reader gives every part. What a look keeps doing is
held beside it: a report whose PUT failed is sent again with no new part, a part that cannot be read is tried
again until it can, and a later attempt after the run ended has the rank judged from its first part. A store is
written here and the intake's answers are made up: no server is needed.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import evidence_records as er
from tensorquill import judge as jd

def _records(run: str, rank: int, first: int, last: int, attempt: int = 1) -> list[dict]:
    return [{"schema_version": 1, "run_id": run, "rank": rank, "attempt": attempt, "step": step, "ts": float(step),
             "loss": 2.0 - step / 1000, "grad_norm": 1.0 + 0.01 * (step % 7)} for step in range(first, last + 1)]


def _part(store: Path, run: str, rank: int, attempt: int, rows: list[dict]) -> Path:
    """One part written as the server writes it; a test that writes one is skipped where the parts cannot be
    written (the SDK's flight extra), and the listing's test, which writes only empty files, runs everywhere."""
    pa = pytest.importorskip("pyarrow", reason="the parts are written with the SDK's flight extra")
    pq = pytest.importorskip("pyarrow.parquet", reason="the parts are written with the SDK's flight extra")
    from tensorquill.flight import records_to_batch

    folder = store / "runs" / run / f"rank={rank}" / f"attempt={attempt}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder.parent / "attempts.json").write_text(
        json.dumps({"attempts": [{"attempt": number} for number in range(1, attempt + 1)]}), encoding="utf-8")
    path = folder / f"part-{rows[0]['step']:08}-{rows[-1]['step']:08}.parquet"
    pq.write_table(pa.Table.from_batches([records_to_batch(rows)]), path)
    return path


def _finished(store: Path, run: str, ranks: int = 2, parts: int = 3) -> None:
    for rank in range(ranks):
        for index in range(parts):
            _part(store, run, rank, 1, _records(run, rank, index * 10, index * 10 + 9))
    (store / "runs" / run / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "run_id": run, "summary": "finished", "missing_ranks": [],
        "ranks": [{"rank": rank, "attempt": 1, "state": "finished", "last_step": parts * 10 - 1}
                  for rank in range(ranks)]}), encoding="utf-8")


def _judge(store: Path, answers=None) -> tuple[jd.Judge, list[str]]:
    """A judge whose PUTs are answered here: 204, or what `answers(path)` gives when it gives anything."""
    judge = jd.Judge(store, "127.0.0.1:1", "token", log=lambda line: None)
    puts: list[str] = []

    def put(path, body):
        puts.append(path)
        return (answers(path) if answers is not None else None) or (204, "", "")

    judge.put = put
    return judge, puts


@pytest.fixture
def counted(monkeypatch) -> Counter:
    """Counts the listings ordered (`_parquet_parts`), the `attempts.json` reads and the parts opened, on every
    module that reads each name."""
    seen: Counter = Counter()
    listing, order, opened = er._parquet_parts, er.stored_attempt_order, jd._open_part

    def parts(*args, **kwargs):
        seen["listings ordered"] += 1
        return listing(*args, **kwargs)

    def attempts(folder):
        seen["attempts.json reads"] += 1
        return order(folder)

    def opening(part):
        seen["parts opened"] += 1
        return opened(part)

    for module in (er, ev):
        monkeypatch.setattr(module, "_parquet_parts", parts)
        monkeypatch.setattr(module, "stored_attempt_order", attempts)
    monkeypatch.setattr(jd, "_open_part", opening)
    return seen


def test_an_idle_look_orders_no_part_reads_no_attempt_order_and_opens_no_part(tmp_path, counted):
    """Three finished runs let go and an active rank whose parts are all read: a look then lists each rank and
    compares its part names. Before Dec 11, 2026 it also ordered every part of every rank, reading each rank's
    `attempts.json`, and an idle look took 140 ms at 200 finished runs of 2 ranks and 3 parts (Apple M1 Pro)."""
    store = tmp_path / "store"
    for number in range(3):
        _finished(store, f"done-{number}")
    _part(store, "active", 0, 1, _records("active", 0, 0, 9))
    judge, puts = _judge(store)
    judge.look()
    judge.look()
    assert all(f"done-{number}" not in judge.runs for number in range(3))
    counted.clear()
    del puts[:]
    for _ in range(3):
        judge.look()
    assert counted == Counter() and puts == []


def test_a_new_part_is_ordered_alone_and_fed_in_the_store_readers_order(tmp_path, counted):
    """Two parts land on an active rank between two looks, the later one first: they are the only parts ordered,
    with one read of the rank's `attempts.json` (and one each for the newest part its report and its run's object
    name), and the report is the one a judge that read the whole rank at once makes."""
    store = tmp_path / "store"
    _finished(store, "done")
    _part(store, "active", 0, 1, _records("active", 0, 0, 9))
    judge, puts = _judge(store)
    judge.look()
    judge.look()
    counted.clear()
    del puts[:]
    _part(store, "active", 0, 1, _records("active", 0, 20, 29))
    _part(store, "active", 0, 1, _records("active", 0, 10, 19))
    reads: list[dict] = []
    jd.PART_READS = reads
    try:
        judge.look()
    finally:
        jd.PART_READS = None
    assert [read["part"] for read in reads] == ["part-00000010-00000019.parquet", "part-00000020-00000029.parquet"]
    assert counted == {"attempts.json reads": 3, "parts opened": 2}
    fresh, fresh_puts = _judge(store)
    fresh.look()
    report = "/v1/judge/runs/active/ranks/0/report"
    assert report in puts and report in fresh_puts
    assert jd.report_body(judge.report(store / "runs" / "active" / "rank=0", judge.ranks[("active", 0)])) == \
        jd.report_body(fresh.report(store / "runs" / "active" / "rank=0", fresh.ranks[("active", 0)]))


def _odd_rank_folder(folder: Path) -> None:
    """A rank folder holding what a store should not, besides its attempts: a part at its root, a nested folder,
    a folder named like a part, a nested folder of this rank and of another, an attempt `attempts.json` does not
    list, an attempt listed before a lower-numbered one, names the part pattern takes and the step pattern does
    not, scalars objects, other files, and links to a folder and to a part."""
    files = [
        "part-00000005-00000006.parquet",
        "attempt=2/part-00000000-00000009.parquet",
        "attempt=2/part-00000010-00000019.parquet",
        "attempt=1/part-00000000-00000009.parquet",
        "attempt=1/part-00000020-00000029.parquet",
        "attempt=1/sub/deeper/part-00000015-00000016.parquet",
        "attempt=1/part-abc.parquet",
        "attempt=1/part--4-3.parquet",
        "attempt=1/scalars-00000001-00000002.parquet",
        "attempt=1/notes.txt",
        "attempt=1/part-00000030-00000039.parquet.tmp",
        "attempt=7/part-00000000-00000001.parquet",
        "attempt=x/part-00000003-00000004.parquet",
        "rank=0/attempt=3/part-00000040-00000049.parquet",
        "rank=5/attempt=1/part-00000000-00000009.parquet",
        "attempt=2/rank=5/part-00000050-00000059.parquet",
        "attempt=2/part-00000060-00000069.parquet/part-00000070-00000079.parquet",
    ]
    for name in files:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    (folder / "attempts.json").write_text(json.dumps({"attempts": [{"attempt": 2}, {"attempt": 1}]}), encoding="utf-8")
    (folder / "rank=0" / "attempts.json").write_text(json.dumps({"attempts": [{"attempt": 3}]}), encoding="utf-8")
    elsewhere = folder.parent / "elsewhere"
    (elsewhere / "attempt=1").mkdir(parents=True)
    (elsewhere / "attempt=1" / "part-00000090-00000099.parquet").write_bytes(b"")
    os.symlink(elsewhere, folder / "linked")
    os.symlink(elsewhere / "attempt=1", folder / "attempt=1" / "linked")
    os.symlink(elsewhere / "attempt=1" / "part-00000090-00000099.parquet", folder / "attempt=2" / "part-00000080-00000089.parquet")


@pytest.mark.parametrize("attempt_order", ["file", "none", "unreadable"])
def test_the_judges_listing_and_order_are_the_store_readers_on_an_odd_rank_folder(tmp_path, attempt_order):
    """The names the judge lists for a rank are those `_parquet_parts` lists, and the order it gives any of them is
    the order `_parquet_parts` gives them in: a part it left out would never be judged, and the order of parts is
    the detectors' input."""
    folder = tmp_path / "runs" / "r" / "rank=0"
    _odd_rank_folder(folder)
    if attempt_order == "none":
        (folder / "attempts.json").unlink()
    elif attempt_order == "unreadable":
        (folder / "attempts.json").write_text("{", encoding="utf-8")
    store_order = [part.relative_to(folder).as_posix() for part in ev._parquet_parts(folder, 0)]
    listed = jd._part_listing(folder, 0)
    assert listed == set(store_order) and len(store_order) == len(set(store_order))
    everything = [(folder / name, name) for name in sorted(listed, reverse=True)]
    assert [name for _, name in jd._in_part_order(folder, everything)] == store_order
    some = [(folder / name, name) for name in store_order[::3]]
    assert [name for _, name in jd._in_part_order(folder, some[::-1])] == store_order[::3]


def test_a_report_whose_put_failed_is_sent_again_with_no_new_part(tmp_path):
    """A finished run's report refused twice (503): each look after sends it again, though no part comes, and once
    it is taken no look sends it again."""
    store = tmp_path / "store"
    _finished(store, "done")
    refusals = [2]

    def answers(path):
        if path == "/v1/judge/runs/done/ranks/0/report" and refusals[0]:
            refusals[0] -= 1
            return (503, "busy", "made to fail by the test")
        return None

    judge, puts = _judge(store, answers)
    judge.look()
    judge.look()
    assert judge.ranks[("done", 0)].pending and judge.ranks[("done", 0)].judge is not None
    judge.look()
    assert puts.count("/v1/judge/runs/done/ranks/0/report") == 3
    assert not judge.ranks[("done", 0)].pending
    judge.look()
    judge.look()
    assert puts.count("/v1/judge/runs/done/ranks/0/report") == 3


def test_a_part_that_cannot_be_read_is_tried_at_every_look_until_it_can(tmp_path, counted):
    """A finished run whose rank 0 holds a part cut short: the rank waits at it and tries it at every look, its
    other parts left alone; once the part is whole, the rank reads it, reports and is let go."""
    store = tmp_path / "store"
    _finished(store, "done")
    broken = store / "runs" / "done" / "rank=0" / "attempt=1" / "part-00000020-00000029.parquet"
    whole = broken.read_bytes()
    broken.write_bytes(whole[: len(whole) // 2])
    judge, puts = _judge(store)
    judge.look()
    judge.look()
    assert judge.ranks[("done", 0)].waits_at == "attempt=1/part-00000020-00000029.parquet"
    counted.clear()
    judge.look()
    judge.look()
    assert counted["parts opened"] == 2
    broken.write_bytes(whole)
    del puts[:]
    judge.look()
    assert judge.ranks[("done", 0)].waits_at is None and "/v1/judge/runs/done/ranks/0/report" in puts
    judge.look()
    judge.look()
    assert judge.ranks[("done", 0)].judge is None and judge.ranks[("done", 0)].skipped == {
        f"attempt=1/part-{first:08}-{first + 9:08}.parquet" for first in (0, 10, 20)}


def test_a_later_attempt_after_the_run_ended_is_found_and_the_rank_judged_from_its_first_part(tmp_path, counted):
    """A run let go, then a part of a second attempt under one of its ranks: the next look finds it, orders the
    rank's parts and reads every one of them, and the report is a fresh judge's."""
    store = tmp_path / "store"
    _finished(store, "done")
    judge, puts = _judge(store)
    judge.look()
    judge.look()
    counted.clear()
    del puts[:]
    _part(store, "done", 1, 2, _records("done", 1, 25, 34, attempt=2))
    reads: list[dict] = []
    jd.PART_READS = reads
    try:
        judge.look()
    finally:
        jd.PART_READS = None
    assert {(read["rank"], read["part"]) for read in reads} >= {
        (1, "part-00000000-00000009.parquet"), (1, "part-00000025-00000034.parquet")}
    report = "/v1/judge/runs/done/ranks/1/report"
    assert report in puts
    fresh, _ = _judge(store)
    fresh.look()
    assert jd.report_body(judge.report(store / "runs" / "done" / "rank=1", judge.ranks[("done", 1)])) == \
        jd.report_body(fresh.report(store / "runs" / "done" / "rank=1", fresh.ranks[("done", 1)]))
