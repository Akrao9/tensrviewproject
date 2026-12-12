"""A watcher's look after an ordinary append touches no record judged before (Dec 11, 2026).

`watch` kept the detectors' states between looks (`_Incremental`), but each look still handed every
record read so far to `_build_evidence`, which copied each one, checked the ranks and runs of all of
them, and compared the whole prefix with the records of the last look, key by key, before feeding the
new ones; the command line's default rank walked every record once more to collect the ranks, and the
run state walked them again for the newest attempt. At 50,000 records one appended step cost about
89 ms a look, 50,009 records copied and 50,008 compared.

The watcher now keeps a cursor into its `_Tail`: the tail itself, its restart count and how many of its
records the judge was fed. An ordinary append feeds the judge the records after the cursor and nothing
else; the ranks and attempts read are kept by the tail as it reads. A tail read again from the start
(a file cut short, replaced or rewritten, a part changed or gone), other options, and the judge's own
"start_over" (a late row of a replaced attempt, a resume below a step judged, a new router) judge every
record again, as before.

Held here three ways: the records judged before are replaced by objects that raise on any use before
each ordinary append (`_Judged`), the records handed to `RankJudge.feed` are counted, and every look's
file is compared with the same looks judged in full (`_INCREMENTAL_WATCH` off) and with
`build_evidence` on the source as it then is: a `.jsonl` file, its gzip form, a store's Parquet parts,
a resume below the newest step, a new router, a line that is not JSON and a record whose identity is
not valid.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import evidence_rank, evidence_records, evidence_watch, sink
from tensorquill.identity import MalformedRecordError
from test_lane_ad11_costs import _record, _text


class Touched(AssertionError):
    pass


class _Judged:
    """A record judged at an earlier look, put in its place in the tail: any use of it raises."""

    __slots__ = ()

    def __getattribute__(self, name):
        raise Touched(f"a record judged before was read ({name})")

    def _touched(self, *args, **kwargs):
        raise Touched("a record judged before was read")

    __getitem__ = __iter__ = __len__ = __contains__ = __eq__ = __hash__ = __bool__ = _touched


class _Sealing(evidence_records._Tail):
    """The watcher's tail, made to replace the records it holds by `_Judged` before a look the test
    marks (`seal`), so that look can read only the records it reads after them."""

    made: list["_Sealing"] = []

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.seal = False
        self.kept: list | None = None
        _Sealing.made.append(self)

    def poll(self) -> bool:
        if self.seal:
            self.kept = list(self.records)
            self.records[:] = [_Judged() for _ in self.records]
            self.seal = False
        return super().poll()

    @classmethod
    def unseal(cls) -> None:
        """Every record sealed put back in its place, once the look is written, for a later look that
        judges every record again."""
        for tail in cls.made:
            if tail.kept is not None:
                tail.records[: len(tail.kept)] = tail.kept
                tail.kept = None


@pytest.fixture
def counted(monkeypatch):
    """The number of records handed to `RankJudge.feed` since the last `clear`, and the `_Incremental`s
    made, in order."""
    fed: list[int] = []
    real = evidence_rank.RankJudge.feed

    def feed(self, records):
        records = list(records)
        fed.append(len(records))
        return real(self, records)

    monkeypatch.setattr(evidence_rank.RankJudge, "feed", feed)
    made: list = []

    class Kept(ev._Incremental):
        def __init__(self) -> None:
            super().__init__()
            made.append(self)

    for module in (ev, evidence_watch):
        monkeypatch.setattr(module, "_Incremental", Kept)
    _Sealing.made = []
    monkeypatch.setattr(evidence_watch, "_Tail", _Sealing)
    return fed, made


def lines(records) -> bytes:
    return "".join(json.dumps(r) + "\n" for r in records).encode()


def routed(record: dict) -> dict:
    """`record` with a third router the run has not had before."""
    return {**record, "moe": {**record["moe"], "r3": [50] * 8}, "moe_top_k": {**record["moe_top_k"], "r3": 2}}


def append(path: Path, data: bytes) -> None:
    with path.open("ab") as file:
        file.write(sink.gzip_member(data) if path.name.endswith(".gz") else data)


def steps(start: int, stop: int, attempt: int = 1, router: bool = False) -> bytes:
    return lines(routed(_record(s, attempt)) if router else _record(s, attempt) for s in range(start, stop))


def changes_of(path: Path):
    """The changes, one a look, each with the path the watcher's judge is to take and whether the look
    is an ordinary append (its records judged before are sealed)."""
    return [
        (lambda: append(path, steps(0, 140)), ("full", "first look"), False),
        (lambda: append(path, steps(140, 150)), ("incremental", 10), True),
        (lambda: append(path, steps(145, 155, attempt=2)), ("full", "a row at or before a step judged"), False),
        (lambda: append(path, steps(155, 160, attempt=2)), ("incremental", 5), True),
        (lambda: append(path, steps(160, 161, attempt=2, router=True)),
         ("full", "thresholds or a whole-run fact changed"), False),
        (lambda: append(path, steps(161, 166, attempt=2, router=True)), ("incremental", 5), True),
        (lambda: append(path, b"this line is not json\n" + steps(166, 170, attempt=2, router=True)),
         ("incremental", 4), True),
        (lambda: append(path, steps(170, 172, attempt=2, router=True)
                        + lines([{**_record(172, 2), "step": "x"}]) + steps(173, 175, attempt=2, router=True)),
         ("incremental", 2), True),
    ]


def play(path: Path, out: Path, changes, *, incremental: bool, fed=None, made=None, default_rank=None):
    """`watch(path)` through `changes`, one before each look. Returns each look's evidence text, what
    `build_evidence` gives on the file at that look, the judge's path and the records fed, and the error
    the watcher ended with."""
    seen: list[tuple] = []

    class Script:
        looks = 0

        def tick(self):
            change, _, seal = changes[self.looks]
            if seal and incremental:
                _Sealing.made[-1].seal = True
            if fed is not None:
                fed.clear()
            change()
            self.looks += 1

        def look(self, evidence, written, rank=None):
            _Sealing.unseal()
            try:
                full = _text(ev.build_evidence(path))
            except MalformedRecordError:
                full = None
            seen.append((_text(evidence), full, made[0].path if incremental else None,
                         sum(fed) if fed is not None else None, written.read_text()))

    previous = evidence_watch._INCREMENTAL_WATCH
    for module in (ev, evidence_watch):
        setattr(module, "_INCREMENTAL_WATCH", incremental)
    error = None
    try:
        ev.watch(path, out, interval=0.0, polls=len(changes), trigger=Script(), default_rank=default_rank)
    except MalformedRecordError as raised:
        error = raised
    finally:
        for module in (ev, evidence_watch):
            setattr(module, "_INCREMENTAL_WATCH", previous)
    return seen, error


@pytest.mark.parametrize("default_rank", [None, 0])
@pytest.mark.parametrize("name", ["run.rank0.jsonl", "run.rank0.jsonl.gz"])
def test_each_look_of_a_growing_file_is_a_full_judgment_and_an_append_feeds_only_the_new_records(
        tmp_path, counted, name, default_rank):
    fed, made = counted
    path = tmp_path / "a" / name
    path.parent.mkdir()
    changes = changes_of(path)
    seen, error = play(path, tmp_path / "a.json", changes, incremental=True, fed=fed, made=made,
                       default_rank=default_rank)
    other = tmp_path / "b" / name
    other.parent.mkdir()
    again, error_again = play(other, tmp_path / "b.json", changes_of(other), incremental=False)
    assert isinstance(error, MalformedRecordError) and str(error) == str(error_again).replace("/b/", "/a/")
    assert len(seen) == len(changes) == len(again)
    for look, ((given, full, path_taken, records_fed, written), (judged, *_), (_, expected, ordinary)) in enumerate(
            zip(seen, again, changes)):
        assert written == given, look
        assert given == judged.replace(str(tmp_path / "b"), str(tmp_path / "a")), look
        if full is not None:
            assert json.loads(given) == json.loads(full), look
        assert path_taken == expected, look
        if ordinary:
            assert records_fed == expected[1], look
    assert json.loads(seen[-1][0])["lines_left_out"] == 1
    assert json.loads(seen[-1][0])["not_checked"][-1]["check"] == "records"


def test_a_store_s_parts_appended_feed_only_their_rows(tmp_path, counted):
    from test_watchdog import _write_rank_part

    fed, made = counted
    run = tmp_path / "store" / "runs" / "parts"
    folder = run / "rank=0"
    grads = {"grad_norms": {"a": 1.0, "b": 0.5}}
    new_router = {**grads, "moe": {"r": [10, 10], "r2": [5, 7]}}
    changes = [
        (lambda: _write_rank_part(run, 0, range(0, 20), extra=grads), ("full", "first look"), False),
        (lambda: _write_rank_part(run, 0, range(20, 40), extra=grads), ("incremental", 20), True),
        (lambda: _write_rank_part(run, 0, range(40, 60), extra=new_router),
         ("full", "thresholds or a whole-run fact changed"), False),
        (lambda: _write_rank_part(run, 0, range(60, 80), extra=new_router), ("incremental", 20), True),
    ]
    seen: list[tuple] = []

    class Script:
        looks = 0

        def tick(self):
            change, _, seal = changes[self.looks]
            if seal:
                _Sealing.made[-1].seal = True
            fed.clear()
            change()
            self.looks += 1

        def look(self, evidence, written, rank=None):
            _Sealing.unseal()
            full = ev.build_evidence(ev.load_records(folder, all_attempts=True), run_manifest=folder, records_file=folder)
            seen.append((_text(evidence), _text(full), made[0].path, sum(fed)))

    ev.watch(folder, tmp_path / "out.json", interval=0.0, polls=len(changes), trigger=Script(), server_reports=False)
    assert [(given == full, path, count) for given, full, path, count in seen] == [
        (True, ("full", "first look"), 20), (True, ("incremental", 20), 20),
        (True, ("full", "thresholds or a whole-run fact changed"), 20 + 60), (True, ("incremental", 20), 20)]


def test_a_second_rank_under_the_default_rank_judges_the_default_rank_alone_again(tmp_path, counted):
    fed, made = counted
    path = tmp_path / "run.jsonl"
    changes = [
        lambda: append(path, steps(0, 60)),
        lambda: append(path, lines({**_record(s), "rank": 1} for s in range(0, 60))),
        lambda: append(path, steps(60, 70)),
    ]
    looks: list[tuple] = []

    class Script:
        n = 0

        def tick(self):
            if self.n == 2:
                _Sealing.made[-1].seal = True
            fed.clear()
            changes[self.n]()
            self.n += 1

        def look(self, evidence, written, rank=None):
            _Sealing.unseal()
            full = ev.build_evidence(path, rank=0)
            full.pop("ranks_in_source", None)
            looks.append((_text(evidence) == _text(full), made[-1].path, sum(fed), rank))

    ev.watch(path, tmp_path / "out.json", interval=0.0, polls=3, default_rank=0, trigger=Script())
    assert looks == [(True, ("full", "first look"), 60, 0), (True, ("full", "first look"), 60, 0),
                     (True, ("incremental", 10), 10, 0)]


def test_a_watcher_given_the_attempts_order_judges_the_records_in_that_order(tmp_path, counted):
    """`attempt_order` puts the records in the attempts' order before they are judged, which a cursor into
    the file's order cannot follow: such a watcher keeps comparing the records, and its looks are
    `build_evidence`'s with the same order."""
    path = tmp_path / "run.jsonl"
    order = {("inc", 0): [1, 2]}
    changes = [
        lambda: append(path, steps(100, 140, attempt=2) + steps(0, 130, attempt=1)),
        lambda: append(path, steps(140, 150, attempt=2)),
    ]
    seen: list[bool] = []

    class Script:
        n = 0

        def tick(self):
            changes[self.n]()
            self.n += 1

        def look(self, evidence, written, rank=None):
            full = ev.build_evidence(path, attempt_order=order)
            seen.append(json.loads(_text(evidence)) == json.loads(_text(full)))

    ev.watch(path, tmp_path / "out.json", interval=0.0, polls=2, trigger=Script(), attempt_order=order)
    assert seen == [True, True]
    assert ev.build_evidence(path, attempt_order=order)["samples"][-1]["step"] == 149
    assert json.loads(_text(ev.build_evidence(path))) != json.loads(_text(ev.build_evidence(path, attempt_order=order)))
