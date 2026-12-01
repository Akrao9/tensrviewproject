"""`evidence.COLUMN_KINDS` held to what the detectors do: a stored JSON-text column that cannot be read changes the
judgment of no kind outside that column's list.

For every golden record set (`test_golden.py`'s, as `test_rank_judge._golden_sets` makes them without pyarrow), every
list of records in the shared fixture cases that the detectors take (`test_rank_judge._fixture_sets`), and a set
made here for each way a value reaches `extra_json` (`OVERFLOWS`), in both row layouts (protocol 5's typed columns
and protocol 4's JSON text, `_protocol_4_row`): each JSON-text column that holds something is stored as text that
does not parse on one row (chosen by a fixed seed) and on every row that holds it. Against the same rows read back
uncorrupted, every kind whose incidents or `kind_checks` entry differs must be in that column's list and read
`unavailable`, and the `columns_not_read` entry must name the column with its list. Before Nov 30, 2026 the list
of `extra_json` left out `non_finite`, which reads a layer's field the struct has no place for (wave AL's case
6, `{"p99": "nan"}`). The whole sweep (850 corruptions of 236 record sets since the two keys of protocol 7 joined `OVERFLOWS`; 818 of 232 before) takes about 11 s on an Apple M1 Pro
(Nov 30, 2026), so it runs whole in every job, the plain ones too; nothing is sampled but the one row. Dropping any
one kind from any list makes it fail, except `moe_imbalance` from `moe_stats_json` (its diversity rule on a
protocol 4 row), which no set here reaches and which stays listed, and `replica_activation_mismatch` from `extra_json`,
which no rule of one rank reads: it reads `unavailable` where a `not_checked` entry names it, and its place in the
list is held by `test_kind_checks.py`.
"""

from __future__ import annotations

import copy
import json
import random

import pytest

from tensorquill import evidence as ev
from tensorquill import flight
from test_rank_judge import _fixture_sets, _golden_sets

BAD = "{bad json"


def _protocol_4_row(record: dict) -> dict:
    """`record` as a protocol 4 sender stored it: `layers` and `moe_stats` as JSON text in `layers_json` and
    `moe_stats_json`, the whole probe in `probe_json`, no `record_version`, the record's version in `schema_version`;
    the rest as today's sender makes it."""
    rest = {k: v for k, v in record.items() if k not in ("layers", "moe_stats", "probe")}
    row = flight.record_to_row(rest)
    for gone in ("layers", "moe_stats", "probe_maps", "probe_histograms", "record_version"):
        del row[gone]
    row["schema_version"] = record.get("schema_version", 0)
    for key, column in (("layers", "layers_json"), ("moe_stats", "moe_stats_json"), ("probe", "probe_json")):
        row[column] = json.dumps(record[key]) if key in record else None
    return row


LAYOUTS = {"protocol 5": flight.record_to_row, "protocol 4": _protocol_4_row}


def _base(steps: int = 40) -> list[dict]:
    out = []
    for s in range(steps):
        out.append({"schema_version": 1, "run_id": "overflow", "rank": 0, "attempt": 1, "step": s, "ts": 1000.0 + s,
                    "lr": [0.001], "grad_norm": 1.0 + 0.01 * (s % 5), "grad_scale": 65536.0, "step_skipped": False,
                    "data_wait": 0.01, "step_time": 0.1, "grad_norms": {"a": 0.5, "b": 0.5}, "weights_unchanged": [],
                    "update_rms": {"a": 0.001, "b": 0.001}, "weight_norms": {"a": 1.0},
                    "layers": {"blocks.0": {"mean": 0.0, "std": 1.0, "abs_max": 2.0, "zero_frac": 0.0}},
                    "moe": {"r": [5, 4, 6, 5]}, "moe_top_k": {"r": 2}, "moe_stats": {"r": {"diversity": 0.9}},
                    "replica_spread": {"a": [0.0, 0.0]}})
    return out


# Each way a value reaches `extra_json` in protocol 5's layout (`flight._row`), on step 20 of `_base` or on every
# step: a whole value its typed column refuses, a map entry `_SPLIT` refuses, a struct's field or entry `_structs`
# refuses, a scalar `_scalars` sets aside, and keys with no column, the capture's marks among them.
OVERFLOWS = {
    "lr holding a bool": {"lr": [0.001, True]},
    "grad_norm a bool": {"grad_norm": True},
    "grad_norm past a float": {"grad_norm": 10**400},
    "clip_grad_norm as text": {"clip_grad_norm": "x"},
    "grad_scale past a float": {"grad_scale": 10**400},
    "step_skipped a number": {"step_skipped": 1},
    "weights_unchanged a number": {"weights_unchanged": 5},
    "data_wait as text": {"data_wait": "slow"},
    "step_time a bool": {"step_time": True},
    "ts as text": {"ts": "x"},
    "weight_norm as text": {"weight_norm": "x"},
    "a grad_norms entry as text": {"grad_norms": {"a": "x", "b": 0.5}},
    "an update_rms entry a bool": {"update_rms": {"a": True, "b": 0.001}},
    "a weight_norms entry a bool": {"weight_norms": {"a": True}},
    "a moe entry that is not whole numbers": {"moe": {"r": [5, 4, "x", 5]}},
    "a replica_spread entry as text": {"replica_spread": {"a": "x"}},
    "a layer field the struct has no place for": {"layers": {"blocks.0": {"mean": 0.0, "std": 1.0, "abs_max": 2.0,
                                                                          "zero_frac": 0.0, "p99": "nan"}}},
    "a layer field a bool": {"layers": {"blocks.0": {"mean": True, "std": 1.0, "abs_max": 2.0, "zero_frac": 0.0}}},
    "a layer entry that is not an object": {"layers": {"blocks.0": "x"}},
    "a router field as text": {"moe_stats": {"r": {"routed_tokens": 20, "diversity": "x"}}},
    "a scalar that is a bool": {"scalars": {"loss": 1.0, "flag": True}},
    # Keys of protocol 7 with no column: a router's token entropy (`routing_entropy_collapse`'s input) and a probe's
    # block signatures (`replica_probe`, which no rule of one rank reads).
    "a router's token entropy": {"token_entropy": {"r": {"mean": 1.2, "tokens": 20}}},
    "a probe's block signatures": {"replica_probe": {"v": 1, "blocks": {"blocks.0": {"sig": "-46116", "std": 0.8}}}},
    # The names of the unchanged weights held as 16-bit floats (`stalled_weights`'s input beside a mixed weight_dtypes).
    "a 16-bit stall's names": {"weights_unchanged_16bit": ["a"], "weight_dtypes": {"bfloat16": 1, "float32": 1}},
    "the capture's marks": {"moe_refused": {"r": "why"}, "grads_not_read": {"c": "why"}, "layers_not_read": {"d": "why"},
                            "update_not_read": "why", "step_skipped_by": "scaler", "scaler_applied": False,
                            "clip_calls": 1, "optimizer_ownership": "all", "weight_dtypes": {"a": "float32"}},
}


def _overflow_sets() -> list[tuple[str, list[dict]]]:
    out = []
    for name, change in OVERFLOWS.items():
        for where, places in (("on one step", [20]), ("on every step", range(40))):
            records = _base()
            for at in places:
                records[at].update(copy.deepcopy(change))
            out.append((f"{name}, {where}", records))
    return out


def _sets() -> list[tuple[str, list[dict]]]:
    found = []
    given = [(f"golden: {name}", records) for name, records in _golden_sets().items()]
    for name, records in given + [(f"fixture: {where}", records) for where, records in _fixture_sets()]:
        try:
            ev.build_evidence([dict(r) for r in records])
            for record in records:
                flight.record_to_row(record)
        except (ValueError, KeyError, TypeError, ev.MalformedRecordError, flight.MalformedRecordError):
            continue  # records the detectors or the sender refuse (a golden set with no run ID among them)
        found.append((name, records))
    return found + _overflow_sets()


def _judged(rows: list[dict]) -> dict:
    return ev.build_evidence([flight.row_to_record(dict(row)) for row in rows])


def _differing(before: dict, after: dict) -> set[str]:
    """The kinds whose `kind_checks` entry or incidents differ."""
    kinds = {k for k in set(before["kind_checks"]) | set(after["kind_checks"])
             if before["kind_checks"].get(k) != after["kind_checks"].get(k)}

    def by_kind(evidence):
        out: dict[str, list] = {}
        for incident in evidence["incidents"]:
            out.setdefault(incident["kind"], []).append(incident)
        return out

    held, now = by_kind(before), by_kind(after)
    return kinds | {k for k in set(held) | set(now) if held.get(k) != now.get(k)}


def _sweep(sets: list[tuple[str, list[dict]]], schema=None) -> tuple[int, list[str], dict[str, set[str]]]:
    """Corrupts each column of each set in each layout; the count, what broke the rule, and the kinds seen to differ
    for each column."""
    rng = random.Random(20261130)
    count, wrong, seen = 0, [], {}
    for name, records in sets:
        for layout, make in LAYOUTS.items():
            rows = [make(record) if schema is None or layout != "protocol 5" else flight.record_to_row(record, schema)
                    for record in records]
            clean = _judged(rows)
            for column in flight.JSON_OBJECT_COLUMNS:
                held = [at for at, row in enumerate(rows) if row.get(column) is not None]
                if not held:
                    continue
                for how, places in (("one row", [rng.choice(held)]), ("every row", held)):
                    bent = [dict(row) for row in rows]
                    for at in places:
                        bent[at][column] = BAD
                    got = _judged(bent)
                    count += 1
                    where = f"{name}, {layout}, {column} on {how}"
                    listed = list(ev.COLUMN_KINDS[column])
                    entries = [i for i in got.get("not_checked", ()) if i.get("check") == "columns_not_read"
                               and i.get("column") == column]
                    if [(e["kinds"], e["records"]) for e in entries] != [(listed, len(places))]:
                        wrong.append(f"{where}: the entry is {entries}")
                    differ = _differing(clean, got)
                    seen.setdefault(column, set()).update(differ)
                    for kind in sorted(differ):
                        if kind not in listed:
                            wrong.append(f"{where}: {kind} differs and is not in the column's list")
                        elif got["kind_checks"][kind]["value"] != "unavailable":
                            wrong.append(f"{where}: {kind} differs and reads {got['kind_checks'][kind]['value']}")
    return count, wrong, seen


def test_a_column_not_read_changes_no_kind_outside_its_list():
    sets = _sets()
    assert sum(name.startswith("golden: ") for name, _ in sets) > 70
    assert sum(name.startswith("fixture: ") for name, _ in sets) > 100
    count, wrong, seen = _sweep(sets)
    assert wrong == [], "\n".join(wrong[:40])
    assert count > 800, count
    # Each column's list is reached: every listed kind of each column differs somewhere (a listed kind turns
    # `unavailable` once its column is not read), so the sweep judged it.
    for column in flight.JSON_OBJECT_COLUMNS:
        assert set(ev.COLUMN_KINDS[column]) <= seen[column], (column, set(ev.COLUMN_KINDS[column]) - seen[column])


def test_a_layer_field_the_struct_has_no_place_for_is_why_non_finite_is_listed():
    """Wave AL's case 6 (`fixtures/wave_al/cases.json`): a layer's `{"p99": "nan"}` travels in `extra_json`, and
    `non_finite` reads it; with `extra_json` not read the NaN is not seen, so `non_finite` must read `unavailable`."""
    records = dict(_fixture_sets())["wave_al/cases.json/cases/6/records"]
    rows = [flight.record_to_row(r) for r in records]
    assert any('"p99"' in (row["extra_json"] or "") for row in rows)
    clean = _judged(rows)
    assert any(i["kind"] == "non_finite" for i in clean["incidents"])
    got = _judged([dict(row, extra_json=BAD if row["extra_json"] else None) for row in rows])
    assert not any(i["kind"] == "non_finite" for i in got["incidents"])
    assert got["kind_checks"]["non_finite"]["value"] == "unavailable"


def test_values_arrow_refuses_reach_extra_json_and_their_kinds_are_listed():
    """The sender's Arrow check (`flight.record_to_row` given the schema, as `rows_to_send` calls it): a map entry
    whose name Arrow cannot hold (a lone surrogate) and an integer past the column's range travel in `extra_json`;
    a NaN gradient so named is read by `non_finite`."""
    pytest.importorskip("pyarrow", reason="pyarrow is not installed")
    schema = flight.flight_schema()
    records = _base()
    records[20]["grad_norms"] = {"a": 0.5, "b" + chr(0xD800): "nan"}
    records[21]["moe_top_k"] = {"r": 3000000000}
    rows = [flight.record_to_row(r, schema) for r in records]
    assert '"grad_norms"' in rows[20]["extra_json"] and '"moe_top_k"' in rows[21]["extra_json"]
    clean = _judged(rows)
    assert any(i["kind"] == "non_finite" and i["step"] == 20 for i in clean["incidents"])
    got = _judged([dict(row, extra_json=BAD if row["extra_json"] else None) for row in rows])
    assert got["kind_checks"]["non_finite"]["value"] == "unavailable"
    count, wrong, _ = _sweep([("Arrow's refusals", records)], schema)
    assert wrong == [] and count >= 2, wrong
