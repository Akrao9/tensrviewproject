"""`RankJudge`: one rank's records judged a feed at a time give what `build_evidence` gives on every
record fed (lane 1 of the one-engine work, Nov 30, 2026; the one-engine contract, section 2).

- The prefix rule (R1): every golden record set and every record list of the shared fixture cases,
  fed in pieces of 1, 7, 64 and all at once, and in pieces of irregular sizes, gives at each look the
  evidence text `build_evidence` gives on the records fed so far, every key; a feed answered
  `"start_over"` is followed by a new judge fed every record so far in one feed, as a caller does.
  The same with `rank=` for the sets of several ranks. The golden files are the second anchor
  (`test_golden.py`): `build_evidence` on each whole set gives its golden file.
- `"start_over"` (R2): a later attempt that replaces steps judged, a late row of a replaced attempt,
  a row at or before a step judged, a step that is not an `int`, a new or larger router and the first
  clipping record each refuse the feed and the judge; the evidence stays that of the records judged,
  and a new judge fed every record equals `build_evidence`. A new attempt after the newest step and
  a first feed of any order are judged as they come.
- An error inside a rule stops the judge for good: every later call raises it.
- `feed_all` (the judge worker's rebuild) gives what one feed of every record gives, on every list
  and chunking, and holds one chunk of the records at a time.
- The caller's records changed after a feed change nothing the judge gives.
- The costs (R3, R5), counted, not timed: a feed hands every state only its new records; a trend is
  found again only when its series got a point; the work of a feed and of the look after it does not
  grow with the records fed before; and no record fed, nor a copy of one, is reachable from the judge.
  (Until Nov 30, 2026 the server's Rust detectors were held to the same by tests of their own.)

The golden record sets are made here as `test_golden.py` makes them, without `pyarrow` or the binary.
"""

from __future__ import annotations

import copy
import functools
import gc
import importlib.util
import json
import math
import pickle
import random
import re
import sys
import tempfile
import tracemalloc
import weakref
from pathlib import Path

import pytest

import tensorquill
from tensorquill import evidence as ev
from tensorquill import (
    evidence_activations, evidence_all_ranks, evidence_checks, evidence_common, evidence_gradients, evidence_liveness,
    evidence_moe, evidence_rank, evidence_records, evidence_replica, evidence_rerun, evidence_status, evidence_steps,
    evidence_summary, evidence_trends, evidence_watch, evidence_weights,
)
from tensorquill import flight
from test_lane_ad11_costs import _record, _text

FIXTURES = Path(__file__).parent / "fixtures"
CHUNKS = (1, 7, 64, "all")
GENERATE = Path(__file__).resolve().parents[2] / "experiments" / "moe-bakeoff" / "generate.py"


@functools.lru_cache(maxsize=None)
def _golden_sets() -> dict[str, list[dict]]:
    """The record sets of `test_golden.py`, made as it makes them (`_cases.CASES`, and the Gate 1
    fixtures through the SDK's writer and reader) without its import of `pyarrow.flight`, so that
    the plain jobs judge them too."""
    from _cases import CASES

    spec = importlib.util.spec_from_file_location("moe_bakeoff_generate", GENERATE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # `dataclass` looks a class's module up while the script runs
    spec.loader.exec_module(module)
    sets = dict(CASES)
    for fixture in module.FIXTURES:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"{fixture.name}.jsonl"
            sink = tensorquill.JsonlSink(path)
            sink.write(fixture.records())
            sink.close()
            sets[f"gate 1 {fixture.name}"] = tensorquill.load_records(path, all_attempts=True)
    return sets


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


def test_the_token_entropy_count_holds_the_prefix_rule():
    """The input of `routing_entropy_collapse` (`token_entropy`, protocol 7) is counted by the judge's running counts:
    fed in pieces, a resume that rewrites steps among them, every look gives what `build_evidence` gives on the
    records so far, and the count is of the records that count on which the rule judged a router's share: a map with
    no entry, and an entry it cannot read, count for nothing."""
    def record(step: int, attempt: int) -> dict:
        found = {"run_id": "entropy", "rank": 0, "attempt": attempt, "step": step, "ts": float(step + 100 * attempt),
                 "moe": {"r": [5, 4, 6, 5]}, "moe_top_k": {"r": 1}}
        if step % 7 == 0:
            found["token_entropy"] = {}  # no router: carries nothing
        elif step % 5 == 0:
            found["token_entropy"] = {"r": {"mean": "junk", "tokens": 64}}  # not a mean: not judged
        elif step % 3:
            found["token_entropy"] = {"r": {"mean": 0.6 + 0.01 * step, "tokens": 64}}  # under ln 4
        return found

    records = [*(record(s, 1) for s in range(30)), *(record(s, 2) for s in range(20, 40))]
    assert _hold_the_prefix_rule("token entropy", records) > 50
    counted = [r for r in records if (r["attempt"], r["step"] < 20) in ((1, True), (2, False))]
    carried = sum(isinstance((r.get("token_entropy") or {}).get("r", {}).get("mean"), float) for r in counted)
    assert ev.input_counts(counted)["token_entropy"] == carried == 18
    assert sum(bool(r.get("token_entropy")) for r in counted) == 24  # six more carry an entry it cannot read
    judge = ev.RankJudge()
    assert judge.feed([dict(r) for r in records]) == "ok"
    assert judge.evidence()["kind_checks"]["routing_entropy_collapse"] == {
        "value": "checked", "records": carried, "records_needed": 13, "enough_history": True,
        "needs": ev.INPUT_NEEDS["token_entropy"]}


def _entropy_lists() -> dict[str, list[dict]]:
    """Record lists that exercise `routing_entropy_collapse`'s running state: a collapse across feeds, a resume that
    rewrites the collapsing steps, a resume after it that starts the baseline again, a late row of a replaced
    attempt, a router that appears late (a whole-run fact), refusals and entries not judged."""
    def row(step: int, attempt: int, shares: dict, **more) -> dict:
        found = {"run_id": "entropy", "rank": 0, "attempt": attempt, "step": step, "ts": float(step + 1000 * attempt),
                 "lr": [1e-3], "moe": {name: [10] * 8 for name in shares}, "moe_top_k": {name: 2 for name in shares},
                 "token_entropy": {name: {"mean": share * math.log(8), "tokens": 64} for name, share in shares.items()},
                 **more}
        return found

    def share(step: int, low: range) -> float:
        return 0.3 if step in low else 0.8 + 0.01 * (step % 5)

    collapse = [row(s, 1, {"a": share(s, range(20, 26)), "b": share(s, range(0))}) for s in range(40)]
    rewritten = collapse[:24] + [row(s, 2, {"a": 0.8, "b": 0.8}) for s in range(21, 40)]
    restarted = collapse[:30] + [row(s, 2, {"a": share(s, range(33, 36))}) for s in range(30, 50)]
    late = collapse[:30] + [row(s, 2, {"a": 0.8}) for s in range(25, 45)] + [row(s, 1, {"a": 0.3}) for s in (30, 31)]
    late_router = collapse[:20] + [row(s, 1, {"a": share(s, range(20, 26)), "c": 0.8}) for s in range(20, 40)]
    # Gaps: the router absent or marked as read from no token for stretches of 5 and 11 recorded steps around its
    # flagged records, the second stretch breaking a run, a third run then raised (ENTROPY_GAP).
    gaps = [row(s, 1, {"a": 0.8}) for s in range(12)] + [row(s, 1, {"a": 0.3}) for s in (12, 13)]
    gaps += [row(s, 1, {}) | {"token_entropy": {"a": {"mean": None, "tokens": 0, "called": s % 2 == 0}}}
             for s in range(14, 25)]
    gaps += [row(s, 1, {"a": 0.3}) for s in (25, 26)] + [row(s, 1, {"b": 0.8}) for s in range(27, 32)]
    gaps += [row(s, 1, {"a": 0.3}) for s in (32, 33)]
    probabilities = [row(s, 1, {"a": 0.99}) for s in range(20)] + [row(s, 1, {}) for s in range(20, 26)]
    probabilities[20]["token_entropy_refused"] = {"a": "its output reads as probabilities, not logits: at step 20"}
    refused = [dict(r) for r in collapse]
    refused[5] = {**refused[5], "token_entropy_refused": {"g": "why"}}
    refused[22] = {**refused[22], "token_entropy": {"a": {"mean": float("nan"), "tokens": 64}}}
    return {"a collapse fed across feeds": collapse, "a resume that rewrites the collapse": rewritten,
            "a resume that starts the baseline again": restarted, "a late row of a replaced attempt": late,
            "a router that appears late": late_router, "refusals and entries not judged": refused,
            "gaps of the router's own": gaps, "refused as probabilities after twenty records": probabilities}


def test_the_routing_entropy_rule_holds_the_prefix_rule_and_feed_all_through_resumes_and_late_rows():
    """`_RoutingEntropy` is running state in `RankJudge`: on lists that raise it, rewrite it by a resume, start its
    baseline again, come late or name a router late, every look of a judge fed in pieces gives what
    `build_evidence` gives on the records so far, and `feed_all` in every chunking gives what one feed gives."""
    lists = _entropy_lists()
    raised = {name for name, records in lists.items()
              if any(i["kind"] == "routing_entropy_collapse" for i in ev.build_evidence(records)["incidents"])}
    assert raised == set(lists) - {"a resume that rewrites the collapse", "refused as probabilities after twenty records"}, raised
    looks = sum(_hold_the_prefix_rule(name, records) for name, records in lists.items())
    assert looks > 300, looks
    for name, records in lists.items():
        want = _one_feed(records)
        for size in (1, 7, 64, "attempt"):
            assert _feed_all(records, size)[0] == want, (name, size)


def _weight_resume_lists() -> dict[str, list[dict]]:
    """Weight checks on every other step, the weights a reload brings fifty times the first attempt's: the reload
    after the newest step (judged forward) and one that replaces steps (judged again from the first)."""
    def record(step: int, attempt: int, norm: float) -> dict:
        found = {"schema_version": 1, "run_id": "r", "rank": 0, "attempt": attempt, "step": step, "ts": float(step),
                 "grad_norm": 1.0}
        if step % 2 == 0:
            found["weight_norms"] = {"layer.weight": norm, "ln.weight": norm / 2}
        return found

    first = [record(step, 1, 1.0 + step / 100) for step in range(20)]
    return {
        "a reload after the newest step": first + [record(step, 2, 50.0 + step / 10) for step in range(20, 40)],
        "a reload that replaces steps": first + [record(step, 2, 50.0 + step / 10) for step in range(12, 40)],
    }


def test_a_router_refused_for_a_negative_count_holds_the_prefix_rule_and_feed_all():
    """A router whose counts hold a negative number is refused from that record on (Dec 4, 2026): the refusal is
    running state, so at every look of a judge fed in pieces the evidence is what `build_evidence` gives on the records
    so far, before, at and after the refused record, and `feed_all` in every chunking gives what one feed gives."""
    from test_unreadable_map_entries import _negative_mid_run

    records = [{"schema_version": 1, **r, "ts": float(r["step"])} for r in _negative_mid_run()]
    built = ev.build_evidence([dict(r) for r in records])
    assert [(n["check"], n["step"]) for n in built["not_checked"]] == [("router", 5)]
    assert _hold_the_prefix_rule("a negative count at step 5", records) > 40
    want = _one_feed(records)
    for size in (1, 7, 64, "attempt"):
        assert _feed_all(records, size)[0] == want, size


def test_weight_trends_start_again_at_a_reload_and_hold_the_prefix_rule_and_feed_all():
    """`weight_trends` compares each kind's norm with the first weight check of the latest attempt: at every look of a
    judge fed in pieces it is what `build_evidence` gives on the records so far, never a ratio across the reload,
    and `feed_all` in every chunking gives what one feed gives."""
    lists = _weight_resume_lists()
    for name, records in lists.items():
        trends = ev.build_evidence([dict(r) for r in records])["weight_trends"]
        assert trends["baseline_step"] == (20 if name.endswith("newest step") else 12), (name, trends)
        assert all(kind["highest"]["ratio"] < 2 for kind in trends["kinds"].values()), (name, trends)
    looks = sum(_hold_the_prefix_rule(name, records) for name, records in lists.items())
    assert looks > 100, looks
    for name, records in lists.items():
        want = _one_feed(records)
        for size in (1, 7, 64, "attempt"):
            assert _feed_all(records, size)[0] == want, (name, size)


def test_records_with_the_activation_compare_s_key_hold_the_prefix_rule_and_feed_all():
    """`replica_probe` (protocol 7) is compared across ranks by the judge, not by a rank's own rules: a rank's records
    that carry it, fed in pieces through a resume that rewrites steps, late rows of the earlier attempt after the
    later one began, and a probe row whose extra_json could not be read, give at every look what `build_evidence`
    gives on the records so far, and `feed_all` what one feed gives. One rank's evidence calls the kind not
    configured (it compares ranks), and unavailable where a row's extra_json, which holds the key, was not read."""
    from test_columns_not_read import unreadable

    def record(step: int, attempt: int) -> dict:
        found = {"run_id": "acts", "rank": 0, "attempt": attempt, "step": step, "ts": float(step + 100 * attempt),
                 "loss": 1.0, "grad_norm": 1.0 + 0.01 * (step % 5)}
        if step % 5 == 4:
            found["replica"] = {"v": 1, "launch": f"L{attempt}", "group": [0, 1], "device": "cpu",
                                "params": {"w": {"shape": [2], "dtype": "float32", "fp": [1.0, 2.0, 0.5], "sig": "7"}}}
            found["replica_probe"] = {"v": 1, "launch": f"L{attempt}", "group": [0, 1], "device": "cpu",
                                      "device_name": None, "threads": 4, "signature": "fold64-v1", "seed": 0,
                                      "input": {"sig": "3", "shape": [1], "dtype": "int64"},
                                      "buffers": {"sig": "5", "count": 1},
                                      "blocks": {"b": {"shape": [2], "dtype": "float32", "sig": str(step), "std": 0.5,
                                                       "abs_max": 1.0, "nonfinite": 0}}, "unread": {}}
        return found

    records = [*(record(s, 1) for s in range(30)), *(record(s, 2) for s in range(20, 45)),
               *(record(s, 1) for s in range(30, 35))]
    probe_row = next(i for i, r in enumerate(records) if r["attempt"] == 2 and "replica_probe" in r)
    lists = {"resumed with late rows": records, "a probe row not read": unreadable(records, {probe_row}, "extra_json")}
    for name, given in lists.items():
        assert _hold_the_prefix_rule(name, given, sizes=(1, 7, "all")) > 50
        for size in (1, 7, "attempt"):
            assert _feed_all(given, size)[0] == _one_feed(given), (name, size)
    judge = ev.RankJudge()
    assert judge.feed([dict(r) for r in records]) == "ok"
    assert judge.evidence()["kind_checks"]["replica_activation_mismatch"]["value"] == "not_configured"
    judge = ev.RankJudge()
    assert judge.feed([dict(r) for r in lists["a probe row not read"]]) == "ok"
    assert judge.evidence()["kind_checks"]["replica_activation_mismatch"]["value"] == "unavailable"


def _unread_lists() -> dict[str, list[dict]]:
    """Lists whose records carry stored columns that could not be read (`flight.ColumnsNotRead`, as the store's reader
    marks them): at the start, in the middle, at the end, on each side of a resume, and on rows a later attempt rolled
    back (which only the resume rules and the replica comparison read), in the checkpoint, data and extra_json
    columns, on the data cases' five attempts."""
    from _data_cases import attempts
    from test_columns_not_read import unreadable

    records = [record for _, stretch in attempts() for record in stretch]
    resumed = next(i for i in range(1, len(records)) if records[i].get("attempt") != records[i - 1].get("attempt"))
    counted = {id(r) for r in ev.resolve_attempts(records)}
    rolled_back = {i for i, r in enumerate(records) if id(r) not in counted}
    assert len(rolled_back) > 3
    places = {"at the start": {0}, "in the middle": {len(records) // 2}, "at the end": {len(records) - 1},
              "across a resume": {resumed - 1, resumed}, "on rolled-back rows": rolled_back}
    out = {}
    for where, at in places.items():
        for column in ("checkpoint_json", "data_json", "extra_json"):
            out[f"{column} {where}"] = unreadable(records, at, column)
    return out


def test_lists_with_stored_columns_that_could_not_be_read_hold_the_prefix_rule_and_feed_all():
    lists = _unread_lists()
    looks = 0
    for name, records in lists.items():
        looks += _hold_the_prefix_rule(name, records, sizes=(1, 7, "all"), every=5)
        assert '"columns_not_read"' in _full(records), name
        for size in (1, 7, "attempt"):
            assert _feed_all(records, size)[0] == _one_feed(records), (name, size)
    assert len(lists) == 15 and looks > 500, looks


def test_every_golden_record_set_fed_in_pieces_gives_what_build_evidence_gives():
    kinds: set[str] = set()
    not_checked: set[str] = set()
    states: set[str] = set()
    assert len(_golden_sets()) > 70
    for name, records in _golden_sets().items():
        _hold_the_prefix_rule(name, records, every=25)
        for end in range(1, len(records) + 1, max(1, len(records) // 10)):
            evidence = ev.build_evidence(records[:end])
            kinds.update(i["kind"] for i in evidence["incidents"])
            not_checked.update(i["check"] for i in evidence.get("not_checked", ()))
            states.add(evidence["run_state"]["state"])
    # What the prefixes of the golden sets reach, so the rule above is held over each of them.
    assert len(kinds) >= 20 and len(not_checked) >= 4 and len(states) >= 2, (sorted(kinds), not_checked, states)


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
            if case % 3 == 0 and rng.random() < 0.3:
                series.made = None  # as a call cut short leaves it: the thirds are sorted again
            assert series.trend() == ev.robust_trend(steps, values), (case, len(values))


def test_the_work_of_a_feed_and_its_look_does_not_grow_with_the_records_fed_before(monkeypatch):
    """Counted: the records each state is handed, and the points the trends take in, one at a time
    (`bisect.insort`) and by sorting (every item `sorted` sorts in the evidence module), for 100 new
    records after 1,000 and after 3,000."""

    def work(history: int) -> tuple[int, int]:
        judge = ev.RankJudge()
        for start in range(0, history, 500):
            judge.feed([_probed(s) for s in range(start, min(history, start + 500))])
        judge.evidence()
        counted = {"records": 0, "sorted_in": 0, "sorted": 0}
        real = ev.bisect.insort
        monkeypatch.setattr(ev.bisect, "insort", lambda *a, **k: counted.__setitem__(
            "sorted_in", counted["sorted_in"] + 1) or real(*a, **k))

        def sorting(items, **k):
            items = list(items)
            counted["sorted"] += len(items)
            return sorted(items, **k)

        for module in (
            ev, evidence_common, evidence_records, evidence_moe, evidence_steps, evidence_gradients,
            evidence_activations, evidence_trends, evidence_weights, evidence_liveness, evidence_checks,
            evidence_status, evidence_replica, evidence_rank, evidence_all_ranks, evidence_watch, evidence_summary,
            evidence_rerun,
        ):
            monkeypatch.setattr(module, "sorted", sorting, raising=False)
        fed: dict[str, int] = {}
        _count_feeds(monkeypatch, judge, fed)
        judge.feed([_probed(s) for s in range(history, history + 100)])
        judge.evidence()
        monkeypatch.undo()
        return sum(fed.values()), counted["sorted_in"], counted["sorted"]

    # 100 new points are fewer than an eighth of either series, so each is taken in point by point.
    small, large = work(1_000), work(3_000)
    assert small[0] == large[0]
    # The thirds of a trend move by about a third of the new points each: not by the history; and no
    # trend is sorted again (what else the look sorts does not grow with the history either).
    assert large[1] <= small[1] + 10, (small, large)
    assert large[2] <= small[2] + 10, (small, large)


def _reachable(root) -> list[object]:
    """Every object reachable from `root` through the references the garbage collector sees."""
    seen, found, todo = {id(root)}, [], [root]
    while todo:
        item = todo.pop()
        found.append(item)
        for child in gc.get_referents(item):
            if id(child) not in seen and not isinstance(child, type) and not callable(child):
                seen.add(id(child))
                todo.append(child)
    return found


def _kept(records, cut: int) -> list[str]:
    """The marks of the records (or copies of them) still reachable from a judge fed `records`
    through `feed` in two feeds (or, after "start_over", one) and asked for its evidence."""
    marked = [{**record, "_mark": f"record {at}"} for at, record in enumerate(records)]
    judge = ev.RankJudge(samples=False)
    judge.feed(marked[:cut])
    if judge.feed(marked[cut:]) == "start_over":
        judge = ev.RankJudge(samples=False)
        judge.feed(marked)
    judge.evidence()
    return [item["_mark"] for item in _reachable(judge) if isinstance(item, dict) and "_mark" in item]


def test_no_record_fed_is_kept():
    assert _kept([_probed(s) for s in range(200)], 120) == []


def test_no_record_of_a_golden_set_is_kept():
    """Every golden set, so the states of the probe, the weight checks, the checkpoints, the data,
    the replica and the system readings are asked too."""
    for name, records in _golden_sets().items():
        if len({r.get("rank", 0) for r in records}) > 1:
            records = [r for r in records if r.get("rank", 0) == records[0].get("rank", 0)]
        assert _kept(records, len(records) // 2) == [], name


def test_a_record_kept_by_a_judge_would_be_found():
    """The walk above finds a copy of a record kept anywhere the judge reaches."""
    judge = ev.RankJudge()
    judge.feed([{**_record(0), "_mark": "record 0"}])
    judge.stash = [dict(judge.__dict__.get("stash", {})), {"deep": [{**_record(1), "_mark": "record 1"}]}]
    assert [item["_mark"] for item in _reachable(judge) if isinstance(item, dict) and "_mark" in item] == ["record 1"]


def _wreck(value) -> None:
    """Changes every map and list inside `value` in place."""
    if isinstance(value, dict):
        for item in list(value.values()):
            _wreck(item)
        value.clear()
        value["changed"] = 1
    elif isinstance(value, list):
        for item in value:
            _wreck(item)
        value[:] = [7]


def _every_list() -> dict[str, list[dict]]:
    return {**_golden_sets(), **dict(_fixture_sets()), **INTERLEAVED}


def _variants(records) -> list[dict]:
    if "pass rank=" in _full(records):
        return [{"rank": r} for r in sorted({int(x.get("rank", 0)) for x in records})]
    return [{}]


@pytest.mark.parametrize("looks_between", [False, True], ids=["no look between", "a look after each feed"])
def test_records_changed_by_the_caller_after_each_feed_change_nothing_judged(looks_between):
    """What the judge keeps of a record it copies (the replica observation, the scalars a context
    names, a weight check's norms, a save manifest, the dtypes, the gradient norms of the record
    before): over every golden set and fixture list, fed one record at a time, each record's every
    nested map and list changed in place right after its feed (before any look, or with a look after
    each feed), the last evidence is what `build_evidence` gives on clean copies. After "start_over"
    a new judge is fed clean copies of every record so far, which are changed in turn."""
    compared = 0
    for name, records in _every_list().items():
        if looks_between and len(records) > 400:
            continue
        for options in _variants(records):
            want = _full(records, **options)
            if want.startswith(("ValueError", "MalformedRecordError")):
                continue
            clean = json.loads(json.dumps(records, default=str))
            judge = ev.RankJudge(**options)
            for at in range(len(clean)):
                given = [json.loads(json.dumps(clean[at]))]
                if judge.feed(given) == "start_over":
                    judge = ev.RankJudge(**options)
                    given = json.loads(json.dumps(clean[:at + 1]))
                    judge.feed(given)
                for record in given:
                    for value in record.values():
                        _wreck(value)
                if looks_between:
                    judge.evidence()
            assert _text(judge.evidence()) == _full(clean, **options), (name, options)
            compared += 1
    assert compared > 500, compared


def test_feed_all_changes_no_record_it_reads():
    """Neither reading of `feed_all` copies a record (its docstring): no rule changes one."""
    for name, records in _every_list().items():
        given = json.loads(json.dumps(records, default=str))
        before = json.dumps(given, sort_keys=True)
        try:
            ev.RankJudge(rank=_variants(records)[0].get("rank")).feed_all(
                lambda: iter([given[i:i + 7] for i in range(0, len(given), 7)]))
        except ValueError:
            continue
        assert json.dumps(given, sort_keys=True) == before, name


# --- an error inside a rule --------------------------------------------------------------------


@pytest.mark.parametrize("state", ["_GradSpikes", "_LossScale", "_Measurements", "_RepeatedSteps", "_ScalarContext"])
def test_an_error_inside_a_rule_stops_the_judge_for_good(monkeypatch, state):
    """A rule that raises in a later feed leaves its states holding part of that feed: the judge
    refuses from then on, `feed` and `evidence` raising the first error, so the caller can only
    start over; a new judge fed every record gives what `build_evidence` gives."""
    cls = getattr(ev, state)
    real, calls = cls.feed, []

    def failing(self, records):
        calls.append(1)
        if len(calls) == 2:
            raise ZeroDivisionError(f"{state} broke")
        return real(self, records)

    monkeypatch.setattr(cls, "feed", failing)
    records = [_probed(s) for s in range(160)]
    judge = ev.RankJudge()
    assert judge.feed(records[:100]) == "ok"
    with pytest.raises(ZeroDivisionError, match=f"{state} broke") as first:
        judge.feed(records[100:130])
    for call in (lambda: judge.feed(records[130:]), judge.evidence, lambda: judge.feed([])):
        with pytest.raises(ZeroDivisionError) as again:
            call()
        assert again.value is first.value
    monkeypatch.setattr(cls, "feed", real)
    fresh = ev.RankJudge()
    assert fresh.feed(records[:130]) == "ok"
    assert _text(fresh.evidence()) == _full(records[:130])


def test_a_watcher_whose_judge_stopped_at_an_error_starts_a_new_one():
    memo = ev._Incremental()
    records = [_record(s) for s in range(60)]
    assert _text(ev._build_evidence(records[:40], memo)) == _full(records[:40])
    memo.current._stop(RuntimeError("stopped"))
    assert _text(ev._build_evidence(records, memo)) == _full(records)
    assert memo.path == ("full", "the judge stopped at an error")


def test_an_error_while_the_evidence_is_built_does_not_stop_the_judge(monkeypatch):
    """No rule state changes while the evidence is built: an error there is raised at that look, the
    judge goes on, and the next look gives what `build_evidence` gives, through `evidence` and through
    a watcher's `_build_evidence` alike (the same rule on both paths)."""
    records = [_probed(s) for s in range(160)]
    real, calls = ev.kind_checks, []

    def failing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise ZeroDivisionError("a builder broke")
        return real(*args, **kwargs)

    for module in (ev, evidence_rank): monkeypatch.setattr(module, "kind_checks", failing)
    judge = ev.RankJudge()
    judge.feed(records[:100])
    with pytest.raises(ZeroDivisionError):
        judge.evidence()
    assert judge._error is None
    assert judge.feed(records[100:]) == "ok"
    assert _text(judge.evidence()) == _full(records)
    calls.clear()
    memo = ev._Incremental()
    with pytest.raises(ZeroDivisionError):
        ev._build_evidence(records[:100], memo)
    assert memo.current._error is None
    assert _text(ev._build_evidence(records, memo)) == _full(records)
    assert memo.path == ("incremental", 60)


def test_a_trend_cut_short_by_an_error_is_sorted_again_at_the_next_look(monkeypatch):
    """A trend's sorted thirds hold their points at every statement: an error inside `trend` (here
    from `bisect.insort` on its fifth call) leaves them whole, and the next look gives the trend of
    the whole series."""
    judge = ev.RankJudge()
    judge.feed([_probed(s) for s in range(120)])
    judge.evidence()
    judge.feed([_probed(s) for s in range(120, 130)])  # fewer than an eighth: taken in point by point
    real, calls = ev.bisect.insort, []

    def failing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 5:
            raise MemoryError("cut short")
        return real(*args, **kwargs)

    monkeypatch.setattr(ev.bisect, "insort", failing)
    with pytest.raises(MemoryError):
        judge.evidence()
    assert judge._error is None
    assert _text(judge.evidence()) == _full([_probed(s) for s in range(130)])


# --- feed_all ----------------------------------------------------------------------------------


def _by_attempt(records) -> list[list[dict]]:
    chunks: list[list[dict]] = []
    for record in records:
        if chunks and chunks[-1][-1].get("attempt", 0) == record.get("attempt", 0):
            chunks[-1].append(record)
        else:
            chunks.append([record])
    return chunks


def _feed_all(records, size, **options) -> tuple[str, int]:
    """The evidence text of a judge given `records` by `feed_all` in chunks of `size` (or one chunk
    an attempt's stretch), and how often it read them."""
    chunks = _by_attempt(records) if size == "attempt" else [records[i:i + size] for i in range(0, len(records), size)]
    reads = []
    judge = ev.RankJudge(**options)
    try:
        assert judge.feed_all(lambda: reads.append(1) or iter([[dict(r) for r in c] for c in chunks])) == "ok"
        return _text(judge.evidence()), len(reads)
    except (ValueError, ev.MalformedRecordError) as error:
        return f"{type(error).__name__}: {error}", len(reads)


def _one_feed(records, **options) -> str:
    judge = ev.RankJudge(**options)
    try:
        judge.feed([dict(r) for r in records])
        return _text(judge.evidence())
    except (ValueError, ev.MalformedRecordError) as error:
        return f"{type(error).__name__}: {error}"


INTERLEAVED = {
    # A late row of attempt 1 that attempt 2 did not replace, after attempt 2 began: an attempt
    # whose records do not come together (`test_lane_ad11_costs.py`, the same case).
    "late rows below a later attempt": [*(_record(s, 1) for s in range(90)), *(_record(s, 2) for s in range(100, 140)),
                                        *(_record(s, 1) for s in range(90, 100))],
    "late rows a later attempt replaced": [*(_record(s, 1) for s in range(40)), *(_record(s, 2) for s in range(30, 60)),
                                           *(_record(s, 1) for s in range(40, 45))],
    # The rows written again are other rows (another seed), so the order they are judged in shows.
    "a step written twice and steps that go back": [*(_record(s) for s in range(30)), _record(12, seed=1),
                                                     _record(29, seed=1), *(_record(s, seed=1) for s in range(25, 30)),
                                                     *(_record(s) for s in range(30, 50))],
    "a restart of the numbering": [*(_record(s, 1) for s in range(50)), *(_record(s, 2) for s in range(0, 30))],
    "the smallest case": [_record(0), _record(1), _record(0)],
}


def test_feed_all_gives_what_one_feed_gives_on_every_list():
    """Every golden set, every fixture list, the start-over cases and lists whose attempts
    interleave, in chunks of 1, 7, 64 and one a stretch of an attempt; by rank where a list holds
    several."""
    sets = {**_golden_sets(), **dict(_fixture_sets()), **INTERLEAVED}
    compared = more = 0
    for name, records in sets.items():
        variants = [{}]
        whole = _one_feed(records)
        if "pass rank=" in whole:
            variants = [{"rank": r} for r in sorted({int(x.get("rank", 0)) for x in records})]
        for options in variants:
            want = _one_feed(records, **options)
            for size in (1, 7, 64, "attempt"):
                got, reads = _feed_all(records, size, **options)
                assert got == want, (name, options, size)
                more += reads > 2
                compared += 1
    assert compared > 2_500, compared
    assert more >= 1, "an interleaved list is read once an attempt"
    assert _feed_all(INTERLEAVED["the smallest case"], 1)[0] == _full(INTERLEAVED["the smallest case"])


def test_feed_all_then_feed_goes_on_forward():
    records = [_probed(s) for s in range(300)]
    judge = ev.RankJudge()
    judge.feed_all(lambda: iter([records[:100], records[100:200]]))
    assert judge.feed(records[200:]) == "ok"
    assert _text(judge.evidence()) == _full(records)
    assert judge.feed([_record(10)]) == "start_over"


def _second_reading(change) -> BaseException:
    """The error `feed_all` raises when its second reading of 40 records has record 25 changed by
    `change`; the judge refuses from then on."""
    reads = []
    first = [_record(s) for s in range(40)]

    def chunks():
        reads.append(1)
        given = [dict(r) for r in first]
        if len(reads) > 1:
            given[25] = change(dict(given[25]))
        return iter([given[:20], given[20:]])

    judge = ev.RankJudge()
    with pytest.raises((RuntimeError, ev.MalformedRecordError)) as raised:
        judge.feed_all(chunks)
    with pytest.raises(type(raised.value)):
        judge.evidence()
    return raised.value


@pytest.mark.parametrize("change", [
    pytest.param(lambda r: {**r, "step": 99}, id="another step"),
    pytest.param(lambda r: {**r, "rank": 1}, id="another rank"),
    pytest.param(lambda r: {**r, "run_id": "other"}, id="another run"),
    pytest.param(lambda r: {**r, "attempt": 2}, id="another attempt"),
    pytest.param(lambda r: {**r, "moe": {**r["moe"], "r3": [1] * 8}}, id="a new router"),
    pytest.param(lambda r: {**r, "moe": {**r["moe"], "r1": r["moe"]["r1"] + [1]}}, id="a larger router"),
    pytest.param(lambda r: {k: v for k, v in r.items() if k != "clip_grad_norm"}, id="clip_grad_norm dropped"),
])
def test_feed_all_refuses_a_second_reading_with_other_records(change):
    assert "other records" in str(_second_reading(change))


def test_feed_all_checks_the_second_reading_s_identity():
    error = _second_reading(lambda r: {**r, "attempt": "bad"})
    assert isinstance(error, ev.MalformedRecordError) and "record 25 of the records passed" in str(error)


def test_feed_all_judges_the_values_the_second_reading_gives():
    """Values other than those compared are not compared (the docstring): they are judged as read."""
    reads = []
    first = [_record(s) for s in range(40)]

    def chunks():
        reads.append(1)
        return iter([[{**r, "scalars": {"loss": 9.0}} if len(reads) > 1 else dict(r) for r in first]])

    judge = ev.RankJudge()
    judge.feed_all(chunks)
    assert _text(judge.evidence()) == _full([{**r, "scalars": {"loss": 9.0}} for r in first])


# Written from the whole-run judgment of the base, commit 9cf4507, which shares no code with
# `_passes` (the scratch script of lane 1 read the base's `build_evidence` on each list). The lists
# whose attempts do not come together or whose steps go back, which take `_passes`'s reading once an
# attempt and the attempt held whole; no golden set does.
EXPECTED_FROM_THE_BASE = {
    "wave_ae/cases.json/cases/a_step_written_twice_within_one_run/given/records_b": {
        "incidents": [["repeated_steps", 30]], "not_checked": [], "state": "unhealthy", "samples": 0,
        "gradient_trend": {"series": "grad_norm", "points": 61, "first_step": 0, "last_step": 59, "first": 1.003,
                           "last": 1.003, "growth": 1.0, "per_100_steps": 0.0}},
    "wave_an/cases.json/cases/17/input/scalar_only": {
        "incidents": [["repeated_steps", 2]], "not_checked": [], "state": "unhealthy", "samples": 0},
    "late rows below a later attempt": {
        "incidents": [["moe_imbalance", 130], ["starved_experts", 49], ["grad_spike", 120], ["activation_spike", 125]],
        "not_checked": ["resume_lr"], "state": "unhealthy", "superseded_rows": 10, "samples": 280,
        "gradient_trend": {"series": "clip_grad_norm", "points": 140, "first_step": 0, "last_step": 139,
                           "first": 1.1566437204592357, "last": 1.160084043892254, "growth": 1.002974402032505,
                           "per_100_steps": 0.0031642574813884445}},
    "late rows a later attempt replaced": {
        "incidents": [["starved_experts", 49]], "not_checked": ["resume_lr"], "state": "unhealthy",
        "superseded_rows": 5, "samples": 120,
        "gradient_trend": {"series": "clip_grad_norm", "points": 60, "first_step": 0, "last_step": 59,
                           "first": 1.1596696244162747, "last": 1.161816975456841, "growth": 1.001851692064149,
                           "per_100_steps": 0.004629230160372554}},
    "a step written twice and steps that go back": {
        "incidents": [["starved_experts", 42], ["repeated_steps", 12]], "not_checked": [], "state": "unhealthy",
        "samples": 114,
        "gradient_trend": {"series": "clip_grad_norm", "points": 57, "first_step": 0, "last_step": 49,
                           "first": 1.163070930447879, "last": 1.1567841457596155, "growth": 0.9945946678541415,
                           "per_100_steps": -0.01743655530922101}},
    "the smallest case": {"incidents": [["repeated_steps", 0]], "not_checked": [], "state": "unhealthy", "samples": 6},
}


def _close(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0)
    return a == b


@pytest.mark.parametrize("name", list(EXPECTED_FROM_THE_BASE))
def test_the_reading_once_an_attempt_and_the_attempt_held_whole_give_the_base_s_evidence(name):
    """Expected values that do not come from `_passes`: the base's, above, and a property every
    evidence has (the samples in step order). One feed and `feed_all` in chunks of 1, 7 and an
    attempt's stretch."""
    records = {**dict(_fixture_sets()), **INTERLEAVED}[name]
    expected = EXPECTED_FROM_THE_BASE[name]
    texts = [_one_feed(records)] + [_feed_all(records, size)[0] for size in (1, 7, "attempt")]
    for text in texts:
        evidence = json.loads(text)
        found = {"incidents": [[i["kind"], i["step"]] for i in evidence["incidents"]],
                 "not_checked": [i["check"] for i in evidence.get("not_checked", ())],
                 "state": evidence["run_state"]["state"], "samples": len(evidence["samples"]),
                 **{key: evidence[key] for key in ("gradient_trend", "superseded_rows") if key in evidence}}
        assert _close(found, expected), (name, found)
        steps = [sample["step"] for sample in evidence["samples"]]
        assert steps == sorted(steps)


def _tagged(value):
    """A value as a golden file holds it (`test_golden.tagged`): a NaN or an infinity as `$float`."""
    if isinstance(value, float) and not math.isfinite(value):
        return {"$float": "nan" if math.isnan(value) else "inf" if value > 0 else "-inf"}
    if isinstance(value, dict):
        return {key: _tagged(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_tagged(item) for item in value]
    return value


def _changes(held, now, path: str) -> list[str]:
    """`test_golden.changes`: kinds, keys, lengths, order, integers and text exactly, a finite
    number to 1e-12."""
    if type(held) is not type(now):
        return [f"{path}: {held!r} != {now!r}"]
    if isinstance(held, dict):
        out = [f"{path}: keys differ"] if set(held) != set(now) else []
        return out + [d for key in sorted(set(held) & set(now)) for d in _changes(held[key], now[key], f"{path}.{key}")]
    if isinstance(held, list):
        if len(held) != len(now):
            return [f"{path}: {len(held)} items != {len(now)}"]
        return [d for i, (a, b) in enumerate(zip(held, now)) for d in _changes(a, b, f"{path}[{i}]")]
    same = math.isclose(held, now, rel_tol=1e-12, abs_tol=0.0) if isinstance(held, float) else held == now
    return [] if same else [f"{path}: {held!r} != {now!r}"]


def test_feed_all_gives_the_stored_golden_outputs():
    """The golden files hold what the whole-run judgment gave before the judge existed: `feed_all` in
    chunks of 7 and of an attempt's stretch gives each file's frozen keys."""
    golden = Path(__file__).parent / "golden"
    frozen = ("incidents", "kind_checks", "not_checked", "run_state", "samples")
    compared = 0
    for name, records in _golden_sets().items():
        path = golden / (re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") + ".json")
        held = json.loads(path.read_text(encoding="utf-8"))
        for size in (7, "attempt"):
            chunks = _by_attempt(records) if size == "attempt" else [records[i:i + 7] for i in range(0, len(records), 7)]
            judge = ev.RankJudge()
            judge.feed_all(lambda: iter([[dict(r) for r in c] for c in chunks]))
            evidence = judge.evidence()
            now = json.loads(json.dumps(_tagged({key: evidence.get(key, []) for key in frozen}), allow_nan=False))
            found = [d for key in frozen for d in _changes(held[key], now[key], key)]
            assert found == [], (name, size, found[:5])
            compared += 1
    assert compared > 140


def test_feed_all_is_refused_on_a_judge_fed_before_and_when_the_chunks_change():
    records = [_record(s) for s in range(50)]
    judge = ev.RankJudge()
    judge.feed(records[:10])
    with pytest.raises(RuntimeError, match="fed before"):
        judge.feed_all(lambda: iter([records]))
    given = iter([[records[:30]], [records[:29]]])
    judge = ev.RankJudge()
    with pytest.raises(RuntimeError, match="other records"):
        judge.feed_all(lambda: iter(next(given)))
    with pytest.raises(RuntimeError, match="other records"):
        judge.evidence()


class _Chunk(list):
    """A list a weak reference can follow."""


class _Row(dict):
    __slots__ = ("__weakref__",)


def _rows(count: int, size: int):
    """`count` small records made as they are read, `size` to a chunk, each with 2 kB of a list no
    rule reads."""
    for start in range(0, count, size):
        yield _Chunk(_Row({"run_id": "big", "rank": 0, "attempt": 1, "step": s, "grad_norm": 1.0 + s % 7,
                           "scalars": {"loss": 2.0 - s / 1e5}, "padding": [float(s)] * 256})
                     for s in range(start, min(count, start + size)))


def test_feed_all_holds_one_chunk_of_records_at_a_time():
    """20,000 records in chunks of 500, made as they are read: at no time are records of more than
    two chunks alive (the one being read and the one just let go), counted with weak references, and
    the memory traced while the judge reads and judges them stays far below what the records take."""
    alive: list[weakref.ref] = []
    most = 0

    def chunks():
        nonlocal most
        for chunk in _rows(20_000, 500):
            alive.extend(weakref.ref(r) for r in chunk)
            alive.append(weakref.ref(chunk))
            most = max(most, sum(ref() is not None for ref in alive))
            yield chunk

    judge = ev.RankJudge(samples=False)
    tracemalloc.start()
    assert judge.feed_all(chunks) == "ok"
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert most <= 2 * 501, most
    one = ev.RankJudge(samples=False)
    tracemalloc.start()
    one.feed([r for chunk in _rows(20_000, 500) for r in chunk])
    _, held_all = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # Measured on an M1 Pro, Nov 30, 2026: 11.3 MB against 65.6 MB, 6.8 MB of it the judge's state.
    assert peak < 0.3 * held_all, (peak, held_all)
    plain = [{k: v for k, v in r.items() if k != "padding"} for chunk in _rows(20_000, 500) for r in chunk]
    one = ev.RankJudge(samples=False)
    one.feed(plain)
    assert _text(judge.evidence()) == _text(one.evidence())


# --- a look cut short -------------------------------------------------------------------------


class _Interrupt(BaseException):
    """Raised from a trace function, as a KeyboardInterrupt or a signal handler's error can land."""


def _cut_at(code, line: int, hit: int):
    """A trace function that raises `_Interrupt` at the `hit`-th line event of `line` in `code`."""
    seen = [0]

    def local(frame, event, arg):
        if event == "line" and frame.f_lineno == line:
            seen[0] += 1
            if seen[0] == hit:
                raise _Interrupt(f"line {line}, hit {hit}")
        return local

    return lambda frame, event, arg: local if frame.f_code is code else None, seen


def _lines(function) -> list[int]:
    code = function.__code__
    return sorted({line for _, _, line in code.co_lines() if line is not None and line > code.co_firstlineno})


def _generated_seed() -> list[dict]:
    import record_generator

    case = record_generator.generate(9)  # a healthy run with a planted attention logit growth: probes, trends
    return [json.loads(line) for line in case.files()[case.ranks[0]].splitlines() if line.strip()]


def _replica_rank_0() -> list[dict]:
    return [r for r in dict(_fixture_sets())["replica/attribution_cases.json/cases/three_ranks_two_to_one/records"]
            if r.get("rank", 0) == 0]


BUILDERS = {
    # the function, and the lists (with the records judged before the look cut short) it is cut on
    "_TrendSeries.trend": (ev._TrendSeries.trend, ("probed", "everything", "generated seed")),
    "_ReplicaObservations.result": (ev._ReplicaObservations.result, ("replica",)),
    "_ReplicaObservations._compare": (ev._ReplicaObservations._compare, ("replica",)),
    "_RepeatedSteps.result": (ev._RepeatedSteps.result, ("resumes",)),
    "_RepeatedSteps._work_out": (ev._RepeatedSteps._work_out, ("resumes",)),
}


def _cut_lists() -> dict[str, tuple[list[dict], int, int]]:
    """Each list, with where its first look is (0: none) and where the look cut short is."""
    probed = [_probed(s) for s in range(150)]
    resumes = _golden_sets()["resumes, 9 attempts written"]
    return {"probed": (probed, 60, 120), "everything": (_golden_sets()["everything"], 100, 200),
            "generated seed": (_generated_seed(), 60, 120), "replica": (_replica_rank_0(), 0, 1),
            "resumes": (resumes, 0, len(resumes))}


@pytest.mark.parametrize("builder", list(BUILDERS))
def test_a_look_cut_short_anywhere_in_a_builder_leaves_the_next_look_right(builder):
    """A builder that keeps state between looks (a trend's sorted thirds, the replica comparison,
    the repeated steps) cut short at each of its lines in turn, at the 1st, 2nd and 6th time the line
    runs, by an exception raised there (a `BaseException`, as a `KeyboardInterrupt` is): the judge is
    not stopped, and the next look, through `evidence` and through a watcher's `_build_evidence`,
    gives what `build_evidence` gives; so does a look after the rest of the records."""
    function, lists = BUILDERS[builder]
    cut = 0
    for name in lists:
        records, first, look = _cut_lists()[name]
        judge, memo = ev.RankJudge(), ev._Incremental()
        if first:
            judge.feed(records[:first])
            judge.evidence()
            ev._build_evidence(records[:first], memo)
        if judge.feed(records[first:look]) != "ok":  # a whole-run fact changed: judged again in one feed
            judge = ev.RankJudge()
            judge.feed(records[:look])
        want, last = _full(records[:look]), _full(records)
        for line in _lines(function):
            for hit in (1, 2, 6):
                tracer, seen = _cut_at(function.__code__, line, hit)
                cut_judge, cut_memo = copy.deepcopy(judge), copy.deepcopy(memo)
                ran = 0
                for look_at in (cut_judge.evidence, lambda: ev._build_evidence(records[:look], cut_memo)):
                    sys.settrace(tracer)
                    try:
                        look_at()
                    except _Interrupt:
                        cut += 1
                    finally:
                        sys.settrace(None)
                    ran, seen[0] = max(ran, seen[0]), 0
                assert cut_judge._error is None
                assert _text(cut_judge.evidence()) == want, (builder, name, line, hit)
                assert _text(ev._build_evidence(records[:look], cut_memo)) == want, (builder, name, line, hit)
                if look < len(records) and cut_judge.feed(records[look:]) == "ok":
                    assert _text(cut_judge.evidence()) == last, (builder, name, line, hit)
                if ran < hit:
                    break  # the line runs fewer times than this: no later hit either
    assert cut >= 3, cut


# --- a caller that reuses or changes its record maps ------------------------------------------------


def _reusing(chunks):
    """Chunks made in the same dict objects each time: each map cleared and filled again."""
    pool = [{} for _ in range(max(len(c) for c in chunks))]

    def given():
        for chunk in chunks:
            for slot, record in zip(pool, chunk):
                slot.clear()
                slot.update(json.loads(json.dumps(record, default=str)))
            yield pool[:len(chunk)]

    return given


def _wrecking(chunks):
    """Fresh chunks, each one's every nested map and list changed in place before the next is given."""
    def given():
        before = None
        for chunk in chunks:
            if before is not None:
                for record in before:
                    for value in record.values():
                        _wreck(value)
            before = json.loads(json.dumps(chunk, default=str))
            yield before

    return given


@pytest.mark.parametrize("caller", [_reusing, _wrecking], ids=["reuses its maps", "changes the chunk before"])
@pytest.mark.parametrize("size", [1, 7])
def test_feed_all_holds_its_own_copy_of_what_it_keeps_across_a_chunk(caller, size):
    """What `feed_all` holds across a chunk boundary (the pending row of the resume rules, an attempt
    held whole) is its own copy: a caller that reuses its record maps for the next chunk, or changes
    the chunk before in place, gets what `build_evidence` gives on clean copies. Every golden set,
    fixture list and interleaved list, by rank where one holds several."""
    compared = 0
    for name, records in _every_list().items():
        clean = json.loads(json.dumps(records, default=str))
        for options in _variants(clean):
            want = _full(clean, **options)
            if want.startswith(("ValueError", "MalformedRecordError")):
                continue
            chunks = [clean[i:i + size] for i in range(0, len(clean), size)]
            judge = ev.RankJudge(**options)
            judge.feed_all(caller(chunks))
            assert _text(judge.evidence()) == want, (name, options)
            compared += 1
    assert compared > 500


def test_feed_all_holds_no_record_of_the_caller_s_across_a_chunk():
    """Counted with weak references: when the caller makes a chunk, none of the records it gave
    before is alive (the caller holding none), as the docstring says."""
    refs: list[weakref.ref] = []
    most = 0

    def chunks():
        nonlocal most
        for start in range(0, 3_000, 100):
            most = max(most, sum(ref() is not None for ref in refs))
            made = _Chunk(_Row({**_record(s), "padding": [0.0] * 8}) for s in range(start, start + 100))
            refs.extend(weakref.ref(r) for r in made)
            yield made
            del made

    ev.RankJudge(samples=False).feed_all(chunks)
    assert most == 0, most


def test_feed_all_refuses_a_second_reading_without_a_replica_observation_the_first_had():
    """The first reading judges the replica observations and gathered spreads (`_arrival_mark`):
    a second reading that drops one is refused, not judged half with each."""
    records = dict(_fixture_sets())["replica/attribution_cases.json/cases/two_ranks_differ/records"]
    reads = []

    def chunks():
        reads.append(1)
        given = [dict(r) for r in records]
        if len(reads) > 1:
            given = [{k: v for k, v in r.items() if k != "replica"} for r in given]
        return iter([given])

    judge = ev.RankJudge(rank=0)
    with pytest.raises(RuntimeError, match="other records"):
        judge.feed_all(chunks)


def test_feed_all_refuses_a_second_reading_without_a_column_mark_the_first_had():
    """The first reading counts the stored columns not read on every row (`_arrival_mark`): a second reading whose
    record lost its mark is refused, not judged half with each."""
    records = _unread_lists()["data_json on rolled-back rows"]
    reads = []

    def chunks():
        reads.append(1)
        given = [dict(r) for r in records]
        if len(reads) > 1:
            given = [{k: v for k, v in r.items() if k != flight.COLUMNS_NOT_READ} for r in given]
        return iter([given])

    judge = ev.RankJudge(rank=0)
    with pytest.raises(RuntimeError, match="other records"):
        judge.feed_all(chunks)


# --- a trend's new points: one at a time, or sorted again --------------------------------------


def _taken_in(monkeypatch, series) -> tuple[int, int]:
    """The points `series.trend()` takes in one at a time (`bisect.insort`) and by sorting."""
    counted = [0, 0]
    real = ev.bisect.insort
    monkeypatch.setattr(ev.bisect, "insort", lambda *a, **k: counted.__setitem__(0, counted[0] + 1) or real(*a, **k))

    def sorting(items, **k):
        items = list(items)
        counted[1] += len(items)
        return sorted(items, **k)

    for module in (
        ev, evidence_common, evidence_records, evidence_moe, evidence_steps, evidence_gradients, evidence_activations,
        evidence_trends, evidence_weights, evidence_liveness, evidence_checks, evidence_status, evidence_replica,
        evidence_rank, evidence_all_ranks, evidence_watch, evidence_summary, evidence_rerun,
    ):
        monkeypatch.setattr(module, "sorted", sorting, raising=False)
    try:
        series.trend()
    finally:
        monkeypatch.undo()
    return counted[0], counted[1]


def _series(points: int, start: int = 0):
    rng = random.Random(points)
    series = ev._TrendSeries()
    for step in range(start, start + points):
        series.add(step, rng.random())
    return series


def test_a_few_new_points_are_taken_in_one_at_a_time_whatever_the_series_holds(monkeypatch):
    """100 new points on a series of 10,000 and of 30,000: about 133 taken in one at a time (100 into
    the last third, a third of them into the first), none sorted; the same work on either."""
    work = []
    for size in (10_000, 30_000):
        series = _series(size)
        series.trend()
        for step in range(size, size + 100):
            series.add(step, 0.5)
        work.append(_taken_in(monkeypatch, series))
        assert series.trend() == ev.robust_trend(series.steps, series.values)
    assert work[0] == work[1] and work[0][1] == 0 and 100 <= work[0][0] <= 140, work


@pytest.mark.parametrize("size,new", [(1_000, 200), (10_000, 500)], ids=["more than an eighth", "more than 400"])
def test_many_new_points_sort_the_thirds_again(monkeypatch, size, new):
    """More than an eighth of the series new, or more than 400: the two thirds are sorted again, and
    no point is taken in one at a time."""
    series = _series(size)
    series.trend()
    for step in range(size, size + new):
        series.add(step, 0.5)
    one_at_a_time, sorted_again = _taken_in(monkeypatch, series)
    total = size + new
    assert one_at_a_time == 0 and sorted_again == 2 * (total // 3), (one_at_a_time, sorted_again)
    assert series.trend() == ev.robust_trend(series.steps, series.values)


def test_a_look_cut_short_while_it_takes_in_a_few_points_one_at_a_time_is_sorted_again():
    """120 points (130 - i), a look, 10 more: fewer than an eighth, taken in one at a time; a look cut
    at each line of those loops, at the 1st, 2nd and 6th time it runs, leaves the next look giving
    `robust_trend` of the whole series (`last` 22.0; were the cut thirds kept, 21.0)."""
    import inspect

    lines, first = inspect.getsourcelines(ev._TrendSeries.trend)
    loops = [first + at for at, text in enumerate(lines)
             if "bisect.insort" in text or "self.end += 1" in text or "self.start += 1" in text or "del high" in text]
    assert len(loops) >= 5, loops
    cut = 0
    for line in loops:
        for hit in (1, 2, 6):
            series = ev._TrendSeries()
            for i in range(120):
                series.add(i, 130.0 - i)
            series.trend()
            for i in range(120, 130):
                series.add(i, 130.0 - i)
            tracer, seen = _cut_at(ev._TrendSeries.trend.__code__, line, hit)
            sys.settrace(tracer)
            try:
                series.trend()
            except _Interrupt:
                cut += 1
            finally:
                sys.settrace(None)
            assert series.trend() == ev.robust_trend(series.steps, series.values), (line, hit)
    expected = ev.robust_trend(list(range(130)), [130.0 - i for i in range(130)])
    assert expected is not None and expected["last"] == 22.0
    assert cut >= 6, cut


# --- A stall of a weight held as a 16-bit float (shown, or an incident with below_precision="incident") ---------------


def _unreadable(record: dict) -> dict:
    row = flight.record_to_row(dict(record))
    row["extra_json"] = "{bad json"
    return flight.row_to_record(row)


def _stall_lists() -> dict[str, list[dict]]:
    """The shared cases of the 16-bit stall, and lists that resume, replace steps or bring a late row of a replaced
    attempt, on BF16 weights beside a float32 one that stalls later (named 16-bit through `weights_unchanged_16bit`)."""
    cases = json.loads((FIXTURES / "stalled_precision" / "cases.json").read_text(encoding="utf-8"))["cases"]
    lists = {name: case["records"] for name, case in cases.items()}
    # The rows of a case's `unread_extra_json` steps as the store's reader gives them back (marked, keys absent), so
    # a stall raised at an onset that could not say is classed later across the splits.
    for name, case in cases.items():
        unread = set(case.get("unread_extra_json") or ())
        if unread:
            lists[name] = [_unreadable(r) if r["step"] in unread else r for r in case["records"]]
    unclassed = lists["unread_every_row_of_the_stall"]
    lists["a resume while a stall is unclassed"] = [*unclassed, *[{**r, "attempt": 2, "step": r["step"] + 60}
                                                                  for r in cases["all_bf16_below_precision_healthy"]["records"]]]
    # Generated lists with rows unreadable at random (`test_stalled_precision.seed_lists`): one in 30 of the 900.
    from test_stalled_precision import seed_lists

    generator = seed_lists()
    for index, made in enumerate(generator.make_lists()[::30]):
        lists[f"generated list {index * 30}"] = generator.as_stored(made)
    mixed = cases["bf16_then_fp32_later_onset"]["records"]
    again = [{**r, "attempt": 2} for r in mixed if r["step"] >= 30]
    lists["a later attempt replaces steps judged"] = [*[r for r in mixed if r["step"] < 45], *again]
    lists["a late row of the replaced attempt"] = [*[r for r in mixed if r["step"] < 40], *again,
                                                   *[r for r in mixed if 40 <= r["step"] < 45]]
    lists["a resume after the 16-bit onset"] = [*mixed, *[{**r, "attempt": 2, "step": r["step"] + 60} for r in mixed]]
    return lists


@pytest.mark.parametrize("below_precision", ["shown", "incident"])
def test_the_stalls_of_16bit_weights_hold_the_prefix_rule_and_feed_all(below_precision):
    """Fed in pieces, after a start over, or read by `feed_all`, a judge gives `build_evidence` on the records so far,
    with either value of the option: the class of each parameter is fixed at its own onset and the two readings
    (every stall, the stalls of the rest) are kept forward."""
    looks = 0
    for name, records in _stall_lists().items():
        cache: dict[int, str] = {}
        for size in (1, 7, 64, "all"):
            given = len(records) if size == "all" else size
            for end, text in _looks(records, given, below_precision=below_precision):
                if end not in cache:
                    cache[end] = _full(records[:end], below_precision=below_precision)
                assert text == cache[end], (name, size, end)
                looks += 1
        for size in (1, 7, "attempt"):
            assert _feed_all(records, size, below_precision=below_precision)[0] == cache[len(records)], (name, size)
    assert looks > 1_000, looks
    # The lists exercise both readings: a stall shown apart beside a float32 one raised.
    shown = ev.build_evidence(_stall_lists()["a resume after the 16-bit onset"], below_precision=below_precision)
    stalled = [i for i in shown["incidents"] if i["kind"] == "stalled_weights"]
    assert stalled and ("below_precision" in shown["kind_checks"]["stalled_weights"]) is (below_precision == "shown")


def _stalling(step: int, waiting: bool) -> dict:
    """Eight parameters, a weight check on every step, and a stalled set that changes on every check: parameter i is
    unchanged unless (i + step) % 7 is 0, so each stalls for three checks and breaks every seven, and `held` never
    moves (a float32 stall that goes on to the end). With `waiting` every
    row's `extra_json` could not be read (the store reader's mark, the keys it holds absent), so every stall is
    raised unclassed, its dtype not read, until it ends."""
    names = [f"p{i}" for i in range(8)]
    found = {"schema_version": 1, "run_id": "cost", "rank": 0, "attempt": 1, "step": step, "ts": float(step),
             "grad_norms": {n: 1.0 for n in [*names, "held"]}, "grad_norm": 1.0}
    if step:
        found["weights_unchanged"] = [n for i, n in enumerate(names) if (i + step) % 7] + ["held"]
    if waiting:
        found[flight.COLUMNS_NOT_READ] = flight.ColumnsNotRead({"extra_json": "not JSON text"})
    else:
        found["weight_dtypes"] = {"bfloat16": 4, "float32": 4}
        found["weights_unchanged_16bit"] = [n for n in found.get("weights_unchanged", ()) if n != "held" and int(n[1:]) < 4]
    return found


@pytest.mark.parametrize("waiting", [False, True], ids=["classed at onset", "unclassed, its dtype not read"])
def test_the_work_and_the_state_of_the_stall_rule_do_not_grow_with_the_checks_fed_before(monkeypatch, waiting):
    """Counted, for 100 new checks and a look after 650, 6,500 and 65,000 checks with stalls on every one: what the
    stall rule keeps (its sets of unclassed stalls and their names, its onsets' facts, the onsets each reading lists)
    and the parameters it hands the optimizer evidence at a look, where the unclassed stalls are taken into the
    incident on a copy. None grows with the checks: the rule keeps no log of them."""

    def work(history: int) -> tuple[int, int]:
        judge = ev.RankJudge(samples=False)
        for start in range(0, history, 650):
            judge.feed([_stalling(s, waiting) for s in range(start, min(history, start + 650))])
        judge.evidence()
        judge.feed([_stalling(s, waiting) for s in range(history, history + 100)])
        handed = [0]
        real = ev._optimizer_evidence
        for module in (ev, evidence_weights):
            monkeypatch.setattr(module, "_optimizer_evidence", lambda ownership, names: handed.__setitem__(
                0, handed[0] + len(names)) or real(ownership, names))
        judge.evidence()
        monkeypatch.undo()
        rule = judge.stalled
        # Unread: `held`'s stall is still unclassed at the look, taken into the incident there on a copy.
        assert rule.waits == ({"held"} if waiting else set()), rule.waits
        rule.made = {}  # the look's answers, which are the same size whatever came before
        return len(pickle.dumps(rule)), handed[0]

    small, middle, large = work(650), work(6_500), work(65_000)
    # Everything the rule keeps, pickled: only the counts' and steps' digits grow (a few bytes).
    assert large[0] - small[0] < 64 and middle[0] - small[0] < 64, (small, middle, large)
    assert small[1] == middle[1] == large[1], (small, middle, large)
