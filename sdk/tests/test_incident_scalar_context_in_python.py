"""An incident's scalar context, through the Python detectors alone: AQ5-D4, AQ5-D7 and RS12.

Lane 4H added this file on Nov 30, 2026. `test_incident_scalar_context.py` (lane AR-1, Nov 26, 2026) holds these
rules, but its module is skipped without the server binary, so CI's plain jobs never ran its Python tests, and its
case tables were held only as "both engines agree". Here each case's context is written out as
`build_evidence` gave it on Nov 30, 2026 at commit 9cf4507, where both engines agreed, and the module needs
neither pyarrow nor the binary.

- AQ5-D4: an incident on a later writing of a step shows the scalars of the step's first writing, with the median
  of the records before that writing.
- AQ5-D7: a refused entry of `scalars` (text, a bool, a list, a number too large for a float, a null) is absent
  and its siblings are kept; a row stored before the change (the whole map in `extra_json`, the column null) is
  read back by `row_to_record` as the record was.
- RS12 (lane V7): a step written three times in one attempt shows its first writing.
- A step written twice in one attempt is compared across ranks by both its writings (`test_run_detect.py`): Python
  finds rank 1's duplicate of rank 0's batch whichever writing holds it.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from tensorquill import evidence
from tensorquill.data_checks import detect_duplicate_batches
from tensorquill.flight import _plain, record_to_row, row_to_record


# The case tables, copied unchanged from test_incident_scalar_context.py (Nov 30, 2026).
HUGE = 10**400


def _record(step: int, **fields: Any) -> dict[str, Any]:
    return {"schema_version": 1, "run_id": "ar1", "rank": 0, "attempt": 1, "step": step, **fields}


def _starved_twice() -> list[dict[str, Any]]:
    starved = {"r0": [256, 128, 127, 1]}
    last = _record(48, moe=starved, scalars={"loss": 2.0})
    return [_record(step, moe=starved) for step in range(48)] + [last, dict(last)]


def _back(record: dict[str, Any]) -> dict[str, Any]:
    """`record` as `row_to_record` gives it back: a step row reads `ts` and `grad_norm` as present."""
    return {"ts": None, "grad_norm": None, **record}


IMBALANCED = {"r0": [1, 1, 10_000, 1]}

D4_CASES = {
    # The two held in `test_generated_engines.py` (seeds 1863 and 41).
    "AQ5-D4 a MoE incident at a step written twice": [
        _record(26, scalars={"loss": 2.4}), _record(26, scalars={"loss": 2.4}, moe=IMBALANCED)],
    "AQ5-D4 a MoE incident at a step written twice, starved_experts": _starved_twice(),
    # The same with other values, each of which today's Rust read from the incident's own row.
    "the two writings log different values": [
        _record(24, scalars={"loss": 1.0}), _record(25, scalars={"loss": 2.0}),
        _record(26, scalars={"loss": 2.4}), _record(26, scalars={"loss": 3.0}, moe=IMBALANCED)],
    "only the first writing logs a scalar": [_record(26, scalars={"loss": 2.4}), _record(26, moe=IMBALANCED)],
    "only the second writing logs a scalar": [_record(26), _record(26, scalars={"loss": 3.0}, moe=IMBALANCED)],
    "a step written many times": (
        [_record(s, scalars={"loss": 5.0}) for s in range(10)] + [_record(10, scalars={"loss": 1.0})]
        + [_record(10, scalars={"loss": float(at)}) for at in range(2, 201)]
        + [_record(11, scalars={"loss": 9.0}, moe=IMBALANCED)]),
    "a step written many times, the incident on its last writing": (
        [_record(s, scalars={"loss": 5.0}) for s in range(10)] + [_record(10, scalars={"loss": 1.0})]
        + [_record(10, scalars={"loss": float(at)}) for at in range(2, 200)]
        + [_record(10, scalars={"loss": 200.0}, moe=IMBALANCED)]),
    "a gradient spike on a step's second writing": (
        [_record(s, grad_norm=1.0, scalars={"loss": 1.0 + s}) for s in range(30)]
        + [_record(30, grad_norm=1.0, scalars={"loss": 2.4}), _record(30, grad_norm=100.0, scalars={"loss": 3.0})]),
}


def _ctx(value: float, before: float | None) -> dict[str, Any]:
    return {"loss": {"value": value, "median_before": before}}


# Each case's incidents as (kind, step, scalars), Nov 30, 2026.
D4_CONTEXTS = {
    "AQ5-D4 a MoE incident at a step written twice": [
        ("moe_imbalance", 26, _ctx(2.4, None)), ("repeated_steps", 26, _ctx(2.4, None))],
    "AQ5-D4 a MoE incident at a step written twice, starved_experts": [
        ("moe_imbalance", 0, None), ("starved_experts", 48, _ctx(2.0, None)), ("repeated_steps", 48, _ctx(2.0, None))],
    "the two writings log different values": [
        ("moe_imbalance", 26, _ctx(2.4, 1.5)), ("repeated_steps", 26, _ctx(2.4, 1.5))],
    "only the first writing logs a scalar": [
        ("moe_imbalance", 26, _ctx(2.4, None)), ("repeated_steps", 26, _ctx(2.4, None))],
    "only the second writing logs a scalar": [("moe_imbalance", 26, None), ("repeated_steps", 26, None)],
    "a step written many times": [("moe_imbalance", 11, _ctx(9.0, 175.5)), ("repeated_steps", 10, _ctx(1.0, 5.0))],
    "a step written many times, the incident on its last writing": [
        ("moe_imbalance", 10, _ctx(1.0, 5.0)), ("repeated_steps", 10, _ctx(1.0, 5.0))],
    "a gradient spike on a step's second writing": [
        ("grad_spike", 30, _ctx(2.4, 15.5)), ("repeated_steps", 30, _ctx(2.4, 15.5))],
}


def _contexts(records: list[dict[str, Any]]) -> list[tuple]:
    return [(i["kind"], i["step"], i.get("scalars")) for i in evidence.build_evidence(records)["incidents"]]


def test_every_d4_case_has_its_context():
    assert list(D4_CONTEXTS) == list(D4_CASES)


@pytest.mark.parametrize("name", list(D4_CASES))
def test_d4_an_incident_on_a_later_writing_shows_the_first_writings_context(name):
    assert _contexts(D4_CASES[name]) == D4_CONTEXTS[name]


D7_CASES = {
    # The two held in `test_generated_engines.py` (seed 4082): the refused entry alone.
    "AQ5-D7 a scalars entry the column refuses, in an incident's context": [
        _record(115, scalars={"train/loss": -HUGE}), _record(115)],
    "AQ5-D7 a scalars entry the column refuses, a text": [_record(115, scalars={"train/loss": "text"}), _record(115)],
    # With siblings, which both engines keep.
    "a text beside a number": [_record(115, scalars={"train/loss": "text", "acc": 0.5}), _record(115)],
    "a number too large for a float beside a number": [
        _record(115, scalars={"train/loss": -HUGE, "acc": 0.5}), _record(115)],
    "a text and a bool beside a number": [
        _record(115, scalars={"flag": True, "train/loss": "text", "acc": 0.5}), _record(115)],
    "a text beside the sink's nan": [_record(115, scalars={"train/loss": "text", "acc": "nan"}), _record(115)],
    # Seed 3569, which AQ-5 filed under D7: a null, which the column holds as null and Rust's context
    # skips. Python leaves it out too (lane AR-1's choice: a null is no value, as in its median).
    "a null beside a number": [_record(115, scalars={"train/loss": None, "acc": 0.5}), _record(115)],
    "the records before the step hold a text too": (
        [_record(s, scalars={"acc": float(s), "train/loss": "text"}) for s in range(5)]
        + [_record(5, scalars={"acc": 9.0, "train/loss": [1]}), _record(5)]),
}


def _acc(value: Any, before: float | None) -> dict[str, Any]:
    return {"acc": {"value": value, "median_before": before}}


D7_CONTEXTS = {
    "AQ5-D7 a scalars entry the column refuses, in an incident's context": None,
    "AQ5-D7 a scalars entry the column refuses, a text": None,
    "a text beside a number": _acc(0.5, None),
    "a number too large for a float beside a number": _acc(0.5, None),
    "a text and a bool beside a number": _acc(0.5, None),
    "a text beside the sink's nan": _acc("nan", None),
    "a null beside a number": _acc(0.5, None),
    "the records before the step hold a text too": _acc(9.0, 2.0),
}


def test_every_d7_case_has_its_context():
    assert list(D7_CONTEXTS) == list(D7_CASES)


@pytest.mark.parametrize("name", list(D7_CASES))
def test_d7_a_refused_entry_is_left_out_and_its_siblings_are_kept(name):
    found = _contexts(D7_CASES[name])
    step = D7_CASES[name][-1]["step"]
    assert found == [("repeated_steps", step, D7_CONTEXTS[name])]


def test_d7_scalar_context_reads_what_the_column_holds():
    records = [_record(0, scalars={"a": 1.0, "b": None, "c": "nan", "d": "NaN", "e": [1], "f": {}, "g": True,
                                   "h": HUGE, "i": 3})]
    assert evidence.scalar_context(records, 0) == {
        "a": {"value": 1.0, "median_before": None}, "c": {"value": "nan", "median_before": None},
        "i": {"value": 3, "median_before": None}}


def _old_row(record: dict[str, Any]) -> dict[str, Any]:
    """The row a sender built before AQ5-D7: the whole `scalars` map in `extra_json`, the column null."""
    row = record_to_row(record)
    extra = json.loads(row["extra_json"]) if row["extra_json"] else {}
    extra["scalars"] = record["scalars"]
    return {**row, "scalars": None, "extra_json": json.dumps(extra, sort_keys=True, separators=(",", ":"))}


def test_d7_a_row_stored_before_the_change_reads_back_and_keeps_the_sibling():
    shaped = ([_record(s, scalars={"acc": float(s), "train/loss": "text"}) for s in range(4)]
              + [_record(4, scalars={"acc": 9.0, "train/loss": "text", "flag": True}), _record(4)])
    rows = [_old_row(r) if "scalars" in r else record_to_row(r) for r in shaped]
    assert all(r["scalars"] is None for r in rows)
    back = [row_to_record(r) for r in rows]
    assert back == [_back(r) for r in shaped]
    assert _contexts(back) == [("repeated_steps", 4, _acc(9.0, 1.5))]


def test_d7_an_old_row_with_an_oversized_integer_keeps_the_sibling():
    records = [_record(4, scalars={"acc": 0.5, "train/loss": -HUGE}), _record(4)]
    back = [row_to_record(_old_row(records[0])), row_to_record(record_to_row(records[1]))]
    assert back[0]["scalars"]["train/loss"] == -HUGE and type(back[0]["scalars"]["train/loss"]) is int
    assert _contexts(back) == [("repeated_steps", 4, _acc(0.5, None))]


def test_d7_a_refused_entry_travels_aside_and_its_siblings_stay_in_the_column():
    record = _record(3, scalars={"train/loss": "text", "acc": 0.5, "flag": True})
    row = record_to_row(record)
    assert list(row["scalars"]) == [("acc", 0.5)]
    assert json.loads(row["extra_json"]) == {"scalars": {"train/loss": "text", "flag": True}}
    assert row_to_record(row) == _back(record)


@pytest.mark.parametrize("scalars", [{"loss": "text"}, {"loss": "text", "flag": True}, {"loss": HUGE}],
                         ids=["a text", "a text and a bool", "an oversized integer"])
def test_d7_a_map_with_no_held_entry_travels_whole_as_before(scalars):
    record = _record(4, scalars=scalars)
    row = record_to_row(record)
    assert row["scalars"] is None and json.loads(row["extra_json"]) == {"scalars": scalars}
    assert row_to_record(row) == _back(record)


def _pairs(column: Any) -> Any:
    return None if column is None else {k: _plain(v) for k, v in column}


# First written in test_incident_scalar_context.py; held here alone since the copy there was removed.
@pytest.mark.parametrize("scalars", [
    {"loss": 2.0, "acc": "nan"},
    {"loss": 2.0, "flag": True},
    {"flag": True},
    {"loss": 2**53 + 1, "acc": 0.5},
    {},
], ids=["numbers", "a bool", "a bool alone", "past 2**53", "empty"])
def test_d7_a_map_with_nothing_refused_but_a_bool_makes_the_row_it_made_before(scalars):
    """The rows lane W3 and wave AO made: a bool and an integer past 2**53 in `extra_json`, the rest in
    the column (an empty map when nothing else is logged)."""
    row = record_to_row(_record(4, scalars=scalars))
    assert _pairs(row["scalars"]) == {k: float(v) if isinstance(v, int) else v
                                      for k, v in scalars.items() if not isinstance(v, bool)}
    aside = {k: v for k, v in scalars.items() if isinstance(v, bool) or (isinstance(v, int) and v > 2**53)}
    assert (json.loads(row["extra_json"]) if row["extra_json"] else {}) == ({"scalars": aside} if aside else {})


# --- RS12, and a step written twice compared across ranks ------------------------------------------------------


def _rec(step: int, **fields) -> dict:
    return {"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": step, "ts": float(step), **fields}


def _repeated(records: list[dict]) -> dict:
    [incident] = [i for i in evidence.build_evidence(records)["incidents"] if i["kind"] == "repeated_steps"]
    return incident


def test_rs12_a_step_written_three_times_shows_its_first_writing():
    rows = ([_rec(s, scalars={"train/loss": 2.0}) for s in range(10)]
            + [_rec(5, scalars={"train/loss": 7.0}), _rec(5, scalars={"train/loss": 9.0})]
            + [_rec(s, scalars={"train/loss": 2.0}) for s in range(10, 20)])
    assert _repeated(rows)["scalars"] == {"train/loss": {"value": 2.0, "median_before": 2.0}}
    rows = [_rec(0, scalars={"train/loss": 1.0}), _rec(0, scalars={"train/loss": 9.0}), _rec(1, scalars={"train/loss": 3.0})]
    assert _repeated(rows)["scalars"] == {"train/loss": {"value": 1.0, "median_before": None}}


def _ranked(rank: int, steps, batch) -> list[dict]:
    return [{"schema_version": 1, "run_id": "dup", "rank": rank, "attempt": 1, "step": s, "ts": float(s),
             "data": {"batches": 1, "batch_hash": batch(s)}} for s in steps]


def _duplicate(records: list[dict]) -> dict | None:
    return detect_duplicate_batches(evidence.resolve_attempts(list(records)))


def test_a_step_written_twice_in_one_attempt_is_compared_across_ranks_by_both_writings():
    """Rank 1 writes step 3 twice; either writing may hold rank 0's batch of step 3, and Python finds it."""
    zero = _ranked(0, range(6), lambda s: f"v2:r0-{s}")
    twice = [*_ranked(1, range(6), lambda s: "v2:r0-3" if s == 3 else f"v2:r1-{s}"), *_ranked(1, [3], lambda s: "v2:r1-3")]
    again = [*_ranked(1, range(6), lambda s: f"v2:r1-{s}"), *_ranked(1, [3], lambda s: "v2:r0-3")]
    for records in ([*zero, *twice], [*zero, *again]):
        found = _duplicate(records)
        assert found is not None and found["step"] == 3 and found["ranks"] == [0, 1], found
    assert _duplicate([*zero, *_ranked(1, range(6), lambda s: f"v2:r1-{s}")]) is None
