"""`RankJudge`: one rank's records judged a feed at a time give what `build_evidence` gives on every
record fed (lane 1 of the one-engine work, Nov 30, 2026; the one-engine contract, section 2).

- The prefix rule (R1): every golden record set and every record list of the shared fixture cases,
  fed in pieces of 1, 7, 64 and all at once, and in pieces of irregular sizes, gives at each look the
  evidence text `build_evidence` gives on the records fed so far, every key; a feed answered
  `"start_over"` is followed by a new judge fed every record so far in one feed, as a caller does.
  The same with `rank=` for the sets of several ranks. The server's detectors, judged on the same
  prefixes, are the second anchor for the kinds they check.
- `"start_over"` (R2): a later attempt that replaces steps judged, a late row of a replaced attempt,
  a row at or before a step judged, a step that is not an `int`, a new or larger router and the first
  clipping record each refuse the feed and the judge; the evidence stays that of the records judged,
  and a new judge fed every record equals `build_evidence`. A new attempt after the newest step and
  a first feed of any order are judged as they come.
- The costs (R3, R5), counted, not timed: a feed hands every state only its new records; a trend is
  found again only when its series got a point (as the server's `trend_computations` counts, in
  `server/tests/ingest/trend_memo.rs`); the work of a feed and of the look after it does not grow
  with the records fed before (`server/tests/detect_cost_as_history_grows.rs` and
  `server/tests/ingest/trend_cost.rs` time the same for the server); and no record fed is kept.
"""

from __future__ import annotations

import gc
import json
import random
import weakref
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from test_lane_ad11_costs import _record, _text

FIXTURES = Path(__file__).parent / "fixtures"
CHUNKS = (1, 7, 64, "all")


def _fixture_sets() -> list[tuple[str, list[dict]]]:
    """Every list of records in the shared fixture cases (a list of objects that each have a step)."""
    found: list[tuple[str, list[dict]]] = []

    def walk(node, where):
        if isinstance(node, list) and node and all(isinstance(x, dict) and "step" in x for x in node):
            found.append((where, node))
            return
        items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
        for key, value in items:
            walk(value, f"{where}/{key}")

    for path in sorted(FIXTURES.glob("*/*.json")):
        walk(json.loads(path.read_text()), f"{path.parent.name}/{path.name}")
    return found


def _full(records, **options) -> str:
    try:
        return _text(ev.build_evidence([dict(r) for r in records], **options))
    except (ValueError, ev.MalformedRecordError) as error:
        return f"{type(error).__name__}: {error}"


def _looks(records, size, rng=None, **options):
    """Feeds a judge `records` `size` at a time (a random size each time with `rng`); after a
    "start_over" a new judge is fed every record so far in one feed. Yields each look's end and text."""
    judge = ev.RankJudge(**options)
    end = 0
    while end < len(records):
        step = rng.randint(1, max(2, len(records) // 5)) if rng is not None else size
        new, end = records[end:end + step], min(len(records), end + step)
        try:
            if judge.feed([dict(r) for r in new]) == "start_over":
                judge = ev.RankJudge(**options)
                assert judge.feed([dict(r) for r in records[:end]]) == "ok", "a first feed is never refused"
            yield end, _text(judge.evidence())
        except (ValueError, ev.MalformedRecordError) as error:
            yield end, f"{type(error).__name__}: {error}"
            return


def _hold_the_prefix_rule(name, records, sizes=CHUNKS, every=1) -> int:
    variants = [{}]
    if "pass rank=" in _full(records):
        variants = [{"rank": r} for r in sorted({int(x.get("rank", 0)) for x in records})]
    rng = random.Random(len(records))
    looks = 0
    for options in variants:
        cache: dict[int, str] = {}
        for size in (*sizes, "random"):
            given = len(records) if size == "all" else size
            for end, text in _looks(records, given, rng if size == "random" else None, **options):
                if end % every and end != len(records) and end > 40:
                    continue
                if end not in cache:
                    cache[end] = _full(records[:end], **options)
                assert text == cache[end], (name, options, size, end)
                looks += 1
    return looks


def test_every_fixture_record_list_fed_in_pieces_gives_what_build_evidence_gives():
    sets = _fixture_sets()
    looks = sum(_hold_the_prefix_rule(name, records, every=9) for name, records in sets)
    assert len(sets) > 400 and looks > 5_000, (len(sets), looks)


def test_every_golden_record_set_fed_in_pieces_gives_what_build_evidence_gives():
    golden = pytest.importorskip("test_golden")
    kinds: set[str] = set()
    not_checked: set[str] = set()
    states: set[str] = set()
    for name in golden.NAMES:
        records = golden.records(name)
        _hold_the_prefix_rule(name, records, every=25)
        for end in range(1, len(records) + 1, max(1, len(records) // 10)):
            evidence = ev.build_evidence(records[:end])
            kinds.update(i["kind"] for i in evidence["incidents"])
            not_checked.update(i["check"] for i in evidence.get("not_checked", ()))
            states.add(evidence["run_state"]["state"])
    # What the prefixes of the golden sets reach, so the rule above is held over each of them.
    assert len(kinds) >= 20 and len(not_checked) >= 4 and len(states) >= 2, (sorted(kinds), not_checked, states)


def test_the_server_s_detectors_on_the_same_prefixes_give_what_the_judge_gives():
    """The second anchor, while the Rust detectors exist: on prefixes of each golden set, the judge
    fed in pieces of 7 and the server's detectors on the same records give the same frozen keys
    (`incidents`, `kind_checks`, `not_checked`, `run_state`, `samples`), compared as
    `test_golden.py` compares the two engines."""
    golden = pytest.importorskip("test_golden")
    from test_server_detectors import differences

    if golden.BINARY is None:
        pytest.skip("no tensorquill-server binary built (cargo build --manifest-path server/Cargo.toml)")
    compared = 0
    for name in golden.NAMES:
        records = golden.records(name)
        for end in sorted({len(records) // 3, (2 * len(records)) // 3, len(records)} - {0}):
            prefix = records[:end]
            try:
                rust = ev.build_evidence([dict(r) for r in prefix], detectors="rust", server_binary=golden.BINARY)
            except ValueError:
                continue
            *_, text = (text for _, text in _looks(prefix, 7))
            ours = golden.untagged(golden.parsed(golden.text(golden.tagged(json.loads(text)))))
            found = [d for key in golden.FROZEN for d in differences(ours.get(key, []), rust.get(key, []), key)]
            assert found == [], (name, end, found[:3])
            compared += 1
    assert compared > 50


# --- start_over ------------------------------------------------------------------------------


def _start_over(first, then, why, **options):
    judge = ev.RankJudge(**options)
    assert judge.feed(first) == "ok"
    assert judge.feed(then) == "start_over"
    assert judge.why == why
    assert _text(judge.evidence()) == _full(first, **options), "the evidence stays that of the records judged"
    with pytest.raises(RuntimeError, match="start_over"):
        judge.feed(then)
    fresh = ev.RankJudge(**options)
    assert fresh.feed([*first, *then]) == "ok"
    assert _text(fresh.evidence()) == _full([*first, *then], **options)


def test_a_later_attempt_that_replaces_steps_judged_starts_over():
    _start_over([_record(s, 1) for s in range(60)], [_record(s, 2) for s in range(40, 70)],
                "a row at or before a step judged")


def test_a_late_row_of_a_replaced_attempt_starts_over():
    _start_over([*(_record(s, 1) for s in range(40)), *(_record(s, 2) for s in range(40, 60))], [_record(60, 1)],
                "a row of an attempt that is not the newest")


def test_a_row_at_or_before_a_step_judged_starts_over():
    for late in (59, 30, 0):
        _start_over([_record(s) for s in range(60)], [_record(60), _record(late)], "a row at or before a step judged")


def test_a_router_not_seen_before_or_larger_and_the_first_clipping_record_start_over():
    plain = [{k: v for k, v in _record(s).items() if k != "clip_grad_norm"} for s in range(40)]
    _start_over(plain, [_record(40)], "a whole-run fact changed")  # clips from here
    wider = _record(40)
    wider["moe"] = {**wider["moe"], "r1": wider["moe"]["r1"] + [5]}
    _start_over([_record(s) for s in range(40)], [wider], "a whole-run fact changed")
    third = _record(40)
    third["moe"] = {**third["moe"], "r3": [1] * 8}
    _start_over([_record(s) for s in range(40)], [third], "a whole-run fact changed")


def test_a_step_that_is_not_an_int_starts_over():
    """The identity check refuses such a record before `feed` judges it; the judge's own guard is held
    here through what a watcher hands it (records it checked itself)."""
    judge = ev.RankJudge()
    assert judge._take([_record(s) for s in range(20)]) == "ok"
    assert judge._take([{**_record(20), "step": 20.0}]) == "start_over"
    assert judge.why == "a step that is not a whole number"


def test_a_new_attempt_after_the_newest_step_and_a_first_feed_of_any_order_are_judged_as_they_come():
    judge = ev.RankJudge()
    first = [*(_record(s, 1) for s in range(80)), *(_record(s, 2) for s in range(50, 90)), _record(85, 1)]
    assert judge.feed(first) == "ok"
    then = [_record(s, 3) for s in range(95, 140)]
    assert judge.feed(then) == "ok"
    assert _text(judge.evidence()) == _full([*first, *then])


def test_experts_per_token_that_change_in_mid_run_are_judged_forward():
    """`moe_top_k` is read step by step (`_MoeSamples`, BUG-13), so a change of it is no whole-run fact."""
    records = [_record(s) for s in range(120)]
    for record in records[60:]:
        record["moe_top_k"] = {"r1": 1, "r2": 3}
    judge = ev.RankJudge()
    assert judge.feed(records[:60]) == "ok" and judge.feed(records[60:]) == "ok"
    assert _text(judge.evidence()) == _full(records)
    assert judge.evidence()["top_k"] == {"r1": 1, "r2": 3}


def test_records_of_several_ranks_or_runs_and_a_malformed_record_are_refused_as_build_evidence_refuses_them():
    other_rank = [_record(s) for s in range(5)] + [{**_record(5), "rank": 1}]
    other_run = [_record(s) for s in range(5)] + [{**_record(5), "run_id": "other"}]
    for records in (other_rank, other_run):
        judge = ev.RankJudge()
        assert judge.feed(records[:3]) == "ok"
        with pytest.raises(ValueError) as raised:
            judge.feed(records[3:])
        assert f"ValueError: {raised.value}" == _full(records)
        with pytest.raises(ValueError):
            judge.evidence()
    judge = ev.RankJudge(rank=0)
    assert judge.feed(other_rank[:3]) == "ok" and judge.feed(other_rank[3:]) == "ok"
    assert _text(judge.evidence()) == _full(other_rank, rank=0)
    assert judge.evidence()["ranks_in_source"] == [0, 1]
    # A feed refused with "start_over" is not judged: its ranks are not among those the source held.
    judge = ev.RankJudge(rank=0)
    assert judge.feed(other_rank[:3]) == "ok"
    assert judge.feed([_record(1), {**_record(9), "rank": 2}]) == "start_over"
    assert "ranks_in_source" not in judge.evidence()
    judge = ev.RankJudge()
    judge.feed([_record(s) for s in range(3)])
    with pytest.raises(ev.MalformedRecordError, match="record 4 of the records passed"):
        judge.feed([_record(3), {**_record(4), "step": -1}])


def test_a_judge_that_keeps_no_samples_gives_the_same_evidence_with_its_samples_empty():
    records = [_record(s) for s in range(200)]
    judge = ev.RankJudge(samples=False)
    for start in range(0, 200, 30):
        assert judge.feed(records[start:start + 30]) == "ok"
    given, full = judge.evidence(), ev.build_evidence(records)
    assert given["samples"] == [] and full["samples"] and judge.moe.samples == []
    assert _text({**given, "samples": full["samples"]}) == _text(full)


# --- costs, counted --------------------------------------------------------------------------


# The states fed the MoE samples the records made (two routers: two a record), not records.
SAMPLE_STATES = ("starved", "starved_firsts", "starts")


def _count_feeds(monkeypatch, judge, counted: dict[str, int]) -> None:
    """Counts what each of `judge`'s states is fed, by its name on the judge (one state a class)."""
    states = {name: value for name, value in vars(judge).items() if hasattr(type(value), "feed")}
    by_class = {type(state): name for name, state in states.items()}
    assert len(by_class) == len(states), "one state a class"
    by_class[ev._Said] = "said"  # the four not_checked entries said once, four states of one class

    for cls, name in by_class.items():
        def counting(self, records, _feed=cls.feed, _name=name):
            records = list(records)
            counted[_name] = counted.get(_name, 0) + len(records)
            return _feed(self, records)

        monkeypatch.setattr(cls, "feed", counting)


def test_a_feed_hands_every_state_only_its_new_records(monkeypatch):
    fed: dict[str, int] = {}
    judge = ev.RankJudge()
    judge.feed([_record(s) for s in range(300)])
    _count_feeds(monkeypatch, judge, fed)
    judge.feed([_record(s) for s in range(300, 350)])
    judge.evidence()
    assert len(fed) >= 25, fed
    assert {name: n for name, n in fed.items() if name not in (*SAMPLE_STATES, "said")} == {
        name: 50 for name in fed if name not in (*SAMPLE_STATES, "said")}
    assert fed["said"] == 4 * 50
    assert all(fed[name] == 100 for name in SAMPLE_STATES)


def _probed(step: int, modules=("a.0", "a.1"), norm: bool = True) -> dict:
    """`_record` with, every fifth step, a probe of attention modules (their largest logit)."""
    record = _record(step)
    if not norm:
        record = {k: v for k, v in record.items() if k not in ("grad_norm", "clip_grad_norm")}
    if step % 5 == 0 and modules:
        record["probe"] = {"attention": {m: {"max_logit": [2.0 + step / (20 + i)]} for i, m in enumerate(modules)}}
    return record


def _found(judge) -> dict[str, int]:
    series = {"gradient": judge.measurements.gradient, **judge.measurements.attention}
    return {name: s.computations for name, s in series.items()}


def test_a_trend_is_found_again_only_when_its_series_got_a_point():
    """`server/tests/ingest/trend_memo.rs` and `the_memoized_report_is_the_unmemoized_one_at_every_part`
    (`trend_cost_tests.rs`): a look finds a series' trend again only when the series got a point,
    and what it gives is the whole-run function's at every look."""
    judge = ev.RankJudge()
    records = [_probed(s) for s in range(100)]
    judge.feed(records)
    judge.evidence()
    made = _found(judge)
    assert made == {"gradient": 1, "a.0": 1, "a.1": 1}
    judge.evidence()
    assert _found(judge) == made, "a look with nothing new finds no trend again"
    parts = [
        ([_probed(s, modules=(), norm=False) for s in range(100, 110)], {}),  # nothing a trend reads
        ([_probed(s, modules=(), norm=True) for s in range(110, 120)], {"gradient"}),
        ([_probed(s, modules=("a.1",), norm=False) for s in range(120, 130)], {"a.1"}),
        ([_probed(s) for s in range(130, 140)], {"gradient", "a.0", "a.1"}),
    ]
    for part, changed in parts:
        before = _found(judge)
        judge.feed(part)
        records += part
        assert _text(judge.evidence()) == _full(records)
        assert {name for name, n in _found(judge).items() if n != before.get(name, 0)} == set(changed)
    # A resume after the newest step continues every series (`trend_memo.rs`, its resume).
    resumed = [{**_probed(s), "attempt": 2} for s in range(140, 150)]
    before = _found(judge)
    assert judge.feed(resumed) == "ok"
    assert _text(judge.evidence()) == _full(records + resumed)
    assert {name for name, n in _found(judge).items() if n != before[name]} == {"gradient", "a.0", "a.1"}


def test_a_trend_kept_as_points_come_is_the_whole_series_trend_at_every_length_and_flush_size():
    """`a_series_trend_is_the_whole_series_form_at_every_length` and `at_random_flush_sizes`
    (`trend_cost_tests.rs`): `_TrendSeries.trend` equals `robust_trend` over the whole series, to the
    bit, with repeated steps and values, ties, zeros and negative values."""
    rng = random.Random(29)
    for case in range(40):
        series = ev._TrendSeries()
        steps: list[int] = []
        values: list[float] = []
        step = rng.randrange(3)
        length = rng.randrange(1, 400)
        while len(values) < length:
            for _ in range(1 if case % 2 else rng.randint(1, 37)):
                step += rng.choice((0, 1, 1, 2, 50))
                value = rng.choice((0.0, -1.5, 3.25, rng.uniform(-5, 5), rng.uniform(0, 1e-9), 1e9))
                series.add(step, value)
                steps.append(step)
                values.append(value)
            assert series.trend() == ev.robust_trend(steps, values), (case, len(values))


def test_the_work_of_a_feed_and_its_look_does_not_grow_with_the_records_fed_before(monkeypatch):
    """Counted: the records each state is handed, the values a trend sorts in (`bisect.insort`) and
    the comparisons of replica observations made, for 100 new records after 100 and after 2,000."""

    def work(history: int) -> tuple[int, int]:
        judge = ev.RankJudge()
        for start in range(0, history, 500):
            judge.feed([_probed(s) for s in range(start, min(history, start + 500))])
        judge.evidence()
        counted = {"records": 0, "sorted_in": 0}
        real = ev.bisect.insort
        monkeypatch.setattr(ev.bisect, "insort", lambda *a, **k: counted.__setitem__(
            "sorted_in", counted["sorted_in"] + 1) or real(*a, **k))
        fed: dict[str, int] = {}
        _count_feeds(monkeypatch, judge, fed)
        judge.feed([_probed(s) for s in range(history, history + 100)])
        judge.evidence()
        monkeypatch.undo()
        return sum(fed.values()), counted["sorted_in"]

    small, large = work(100), work(2_000)
    assert small[0] == large[0]
    # The thirds of a trend move by about a third of the new points each: not by the history.
    assert large[1] <= small[1] + 10, (small, large)


class _Record(dict):
    __slots__ = ("__weakref__",)


def _kept(records, cut: int) -> list[int]:
    """The places of the records still alive after a judge was fed them in two feeds and asked for
    its evidence, the judge still held."""
    judge = ev.RankJudge()
    given = [_Record(r) for r in records]
    refs = [weakref.ref(r) for r in given]
    judge._take(given[:cut])
    if judge._take(given[cut:]) == "start_over":
        judge = ev.RankJudge()
        judge._take(given)
    judge.evidence()
    del given
    gc.collect()
    alive = [at for at, ref in enumerate(refs) if ref() is not None]
    del judge
    return alive


def test_no_record_fed_is_kept():
    assert _kept([_probed(s) for s in range(200)], 120) == []


def test_no_record_of_a_golden_set_is_kept():
    """Every golden set, so the states of the probe, the weight checks, the checkpoints, the data,
    the replica and the system readings are asked too."""
    golden = pytest.importorskip("test_golden")
    for name in golden.NAMES:
        records = [dict(r) for r in golden.records(name)]
        if len({r.get("rank", 0) for r in records}) > 1:
            records = [r for r in records if r.get("rank", 0) == records[0].get("rank", 0)]
        assert _kept(records, len(records) // 2) == [], name
