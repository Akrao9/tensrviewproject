"""The replica rules: parameter drift between replicas (`detect_replica_drift`), the comparison of replica
observations across ranks (`compare_replicas`, `_ReplicaObservations`) with the settings and the attribution
behind a difference, and how the result reads in the evidence, from a status and across ranks
(`replica_kind_check`, `replica_line`, `replica_across_ranks`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`,
`evidence_records`, `evidence_checks`. It must not import `evidence`, nor a module after it in the order
`evidence.py`'s docstring gives.
"""

from __future__ import annotations

import copy
import json
import math
from typing import Any, Iterable, Mapping

from .flight import COLUMNS_NOT_READ, ColumnsNotRead
from .evidence_system import _median, _number as _finite
from .evidence_common import (
    DRIFT_TOLERANCE, NO_PEER_WORDS, UNREAD_SPREAD_STEPS_KEPT, _held_spread_table, _rank_ranges, _spread_table,
    _spread_values,
)
from .evidence_records import check_one_run, in_attempt_order
from .evidence_checks import (
    COLUMNS_NOT_READ_CHECK, NOT_RAISED_LISTED, _cross_unread, _cross_unread_check, _noted, _withheld_summary,
)


def detect_replica_drift(
    records: list[dict[str, Any]], *, tolerance: float = DRIFT_TOLERANCE
) -> dict[str, Any] | None:
    """Return the first step where cross-GPU parameter spread exceeds `tolerance` or is
    not finite (a NaN or Inf weight on some replica).

    Norm, sum and seeded-projection fingerprints are a screening check, not proof of
    equality: the projection catches changes that keep the norm and sum, such as two
    elements swapping places, but a change that keeps all three is still possible.
    Megatron's `check_param_hashes_across_dp_replicas` compares hashes for exact equality.
    Records written before the projection existed carry two values and are read as before.

    The records are judged in step order, records of one step in the order given (wave AJ, A6).
    A parameter's entry that the `replica_spread` column cannot carry (`_spread_values`: an empty
    list, text other than "nan", "inf" and "-inf", a bool, a number too large for a float, anything
    that is not a list) is not judged, and the other parameters of the record are (A4: before, it
    raised `ValueError`). A null, "nan" and "inf" are values that are not finite, as before.
    """
    return _replica_drift(sorted(records, key=lambda r: r["step"]), tolerance)


def _replica_drift(records: Iterable[Mapping[str, Any]], tolerance: float) -> dict[str, Any] | None:
    """`detect_replica_drift` over records in the order given: `build_evidence`'s, which are in
    order already."""
    return _ReplicaDrift(tolerance).feed(records).result()


class _ReplicaDrift:
    """`_replica_drift`'s state, fed records in step order: the first drift found, after which only the
    spreads not raised (`not_raised`) are still read."""

    __slots__ = ("tolerance", "found", "not_raised", "not_raised_count", "not_raised_last")

    def __init__(self, tolerance: float) -> None:
        self.tolerance = tolerance
        self.found: dict[str, Any] | None = None
        # The spreads over the tolerance not raised because their record's extra_json was not read (the store's reader
        # takes a spread from extra_json over the typed column, `flight.row_to_record`, so the one read may not be the
        # one the record held): the steps of the first five, and the count and last step of every one, past the first
        # drift raised too.
        self.not_raised: list[int] = []  # the first `NOT_RAISED_LISTED`
        self.not_raised_count = 0
        self.not_raised_last: int | None = None

    def result(self) -> dict[str, Any] | None:
        return copy.deepcopy(self.found)

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_ReplicaDrift":
        tolerance = self.tolerance
        for record in records:
            if self.found is not None and not _extra_json_not_read(record):
                continue  # past the first drift raised, only the spreads not raised are still counted
            spreads = _spread_table(record)
            if not spreads:
                continue
            diverged = {}
            for name, vals in spreads.items():
                values = _spread_values(vals)
                if not values:  # refused, or `[]`: nothing to judge (Rust finds no drift in it either)
                    continue
                detail = dict(zip(("norm_spread", "sum_spread", "projection_spread"), values))
                if not all(math.isfinite(v) for v in values):
                    # A NaN or Inf weight on any replica makes the spread non-finite, which
                    # compares as no drift; report it instead.
                    diverged[name] = {**detail, "non_finite": True}
                elif max(values) > tolerance:
                    diverged[name] = detail
            if diverged and _extra_json_not_read(record):
                if len(self.not_raised) < NOT_RAISED_LISTED:
                    self.not_raised.append(record["step"])
                self.not_raised_count += 1
                self.not_raised_last = record["step"]
                continue
            if diverged:
                self.found = {
                    "kind": "replica_drift",
                    "step": record["step"],
                    "tolerance": tolerance,
                    "parameters": diverged,
                }
        return self


def _note_unread_over(store: dict[int, dict[str, Any]], rank: int, steps: Mapping[int, set[str]],
                      rows: Mapping[int, int], count: int, first: int, last: int) -> None:
    """Adds to `store` (`_ReplicaObservations.unread_over`) a rank's rows not read with spreads over the tolerance:
    `count` rows, from step `first` to `last`, of which `rows` at each of `steps` (step to the parameters they put
    over). Of the rank's steps only the lowest `UNREAD_SPREAD_STEPS_KEPT` are kept, with their rows and parameters."""
    held = store.setdefault(rank, {"count": 0, "first": first, "last": last, "steps": {}, "rows": {}})
    held["count"] += count
    held["first"], held["last"] = min(held["first"], first), max(held["last"], last)
    for step, names in steps.items():
        if step in held["steps"]:
            held["steps"][step] |= names
            held["rows"][step] += rows[step]
            continue
        held["steps"][step], held["rows"][step] = set(names), rows[step]
        if len(held["steps"]) > UNREAD_SPREAD_STEPS_KEPT:
            highest = max(held["steps"])
            del held["steps"][highest], held["rows"][highest]


def _over_names(table: Mapping[str, Any], tolerance: float) -> list[str]:
    """The parameters a gathered spread table puts over the tolerance, as `_ReplicaDrift` judges one (a value not
    finite counts), sorted, whatever the record's columns not read."""
    names = []
    for name, entry in table.items():
        values = _spread_values(entry)
        if values and (not all(math.isfinite(v) for v in values) or max(values) > tolerance):
            names.append(str(name))
    return sorted(names)


def _extra_json_not_read(record: Mapping[str, Any]) -> bool:
    """Whether the store's reader could not read `record`'s extra_json (its `flight.ColumnsNotRead` mark)."""
    mark = record.get(COLUMNS_NOT_READ)
    return isinstance(mark, ColumnsNotRead) and "extra_json" in mark


_SPREAD_NAMES = ("norm_spread", "sum_spread", "projection_spread")  # as `detect_replica_drift` names them
REPLICA_NOT_COMPARED_LISTED = 20  # steps a `kind_checks` coverage entry lists; the rest are counted


def _fingerprint(value: Any) -> float:
    """One fingerprint as a float. Contract 1 writes one that is not finite as the string "nan",
    "inf" or "-inf"; anything that is not a number is read as not finite."""
    if isinstance(value, bool):
        return math.nan
    if isinstance(value, (int, float)):
        try:
            return float(value)
        except OverflowError:  # Rust reads it as text (`detect/extra_json.rs`), and text as NaN
            return math.nan
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return math.nan
    return math.nan


def _observation(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    found = record.get("replica")
    return found if isinstance(found, Mapping) else None


def _observation_read(observation: Mapping[str, Any]) -> dict[str, Any]:
    """An observation as both engines compare it (REPLICA_OBSERVATION_CONTRACT.md section 1, as
    `replica.rs`'s `observed` reads it; BUG-11):

    - a record whose `v` is not the integer 1 names no group it can be compared in (`group` None:
      the step is `not_established`, why `group`);
    - a `launch` that is not text names no launch;
    - an entry of `params` that is not an object, or whose `fp` is not a list of at least two
      fingerprints (`[norm, sum]`), cannot be compared: it is read as `unread`.
    Everything else is the record's own."""
    version = observation.get("v")
    launch = observation.get("launch")
    params = observation.get("params")
    unread = observation.get("unread")
    held: dict[str, Any] = {}
    not_read: dict[str, Any] = dict(unread) if isinstance(unread, Mapping) else {}
    for name, row in (params.items() if isinstance(params, Mapping) else ()):
        prints = row.get("fp") if isinstance(row, Mapping) else None
        if isinstance(prints, list) and len(prints) >= 2:
            held[name] = row
        else:
            not_read.setdefault(name, "fewer than two fingerprints")
    return {**observation, "launch": launch if isinstance(launch, str) else None,
            "group": observation.get("group") if type(version) is int and version == 1 else None,
            "params": held, "unread": not_read}


def _json_key(value: Any) -> Any:
    """`value` as a key that is equal for two JSON values exactly when `serde_json` finds them
    equal: a signature is compared as the value it is, as Rust compares it (BUG-11), so `123` and
    `"123"`, `true` and `1`, and `1` and `1.0` differ."""
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        return ("float", value)
    if isinstance(value, str):
        return ("str", value)
    if value is None:
        return ("null",)
    if isinstance(value, (list, tuple)):
        return ("list", tuple(_json_key(v) for v in value))
    if isinstance(value, Mapping):
        return ("object", frozenset((str(k), _json_key(v)) for k, v in value.items()))
    return ("other", repr(value))


def _spread_scope(record: Mapping[str, Any]) -> tuple[str, tuple[int, ...]] | None:
    """What a gathered spread says it covers (contract 1): its launch and group, or None when it
    does not say both (an old record, a table the job computed itself, a group not read)."""
    scope = record.get("replica_spread_scope")
    if not isinstance(scope, Mapping):
        return None
    launch, group = scope.get("launch"), scope.get("group")
    if launch is None or not isinstance(group, (list, tuple)):
        return None
    return str(launch), tuple(group)


def _over_tolerance(record: Mapping[str, Any], tolerance: float) -> list[str]:
    """The parameters a gathered spread shows drift on, by today's rule on its own record
    (`detect_replica_drift`, contract 6), sorted."""
    found = _replica_drift([record], tolerance)
    return sorted(found["parameters"]) if found else []


def _compare_one_group(seen: Mapping[int, Mapping[str, Any]], tolerance: float) -> tuple[dict[str, Any], dict[str, Any]]:
    """Contract 3 and 4 for one launch, group and step whose every rank sent an observation:
    the step entry's facts, and the spreads of each parameter that drifted (`_SPREAD_NAMES`,
    or `non_finite`) for the incident's detail."""
    ranks = sorted(seen)
    if len(ranks) < 2:  # a group of one has no rank to be compared with
        return {"fingerprints": "not_compared", "fingerprints_why": "one_rank",
                "signatures": "not_compared", "signatures_why": "one_rank"}, {}
    observed = [seen[rank] for rank in ranks]
    devices = {o.get("device") for o in observed}
    projections = {o.get("projection") for o in observed}
    methods = {o.get("signature") for o in observed}
    prints_comparable = len(devices) == 1
    projection_column = len(projections) == 1 and None not in projections
    signatures_comparable = len(methods) == 1 and None not in methods
    params = [o.get("params") if isinstance(o.get("params"), Mapping) else {} for o in observed]
    unread = [o.get("unread") if isinstance(o.get("unread"), Mapping) else {} for o in observed]
    left_out: dict[str, str] = {}
    drifted: dict[str, dict[str, Any]] = {}
    differing: list[str] = []
    prints_made = signatures_made = 0
    for name in sorted({str(n) for table in (*params, *unread) for n in table}):
        if any(name in table for table in unread):
            left_out[name] = "unread"
            continue
        rows = [table.get(name) for table in params]
        if not all(isinstance(row, Mapping) for row in rows):
            left_out[name] = "not_recorded"
            continue
        kinds = {(tuple(row.get("shape") or ()), row.get("dtype")) for row in rows}  # type: ignore[union-attr]
        if len(kinds) > 1:
            left_out[name] = "shape_dtype"
            continue
        if signatures_comparable:
            signatures_made += 1
            if len({_json_key(row.get("sig")) for row in rows}) > 1:  # type: ignore[union-attr]
                differing.append(name)
        if not prints_comparable:
            continue
        prints_made += 1
        width = 3 if projection_column else 2
        table = [[_fingerprint(v) for v in list(row.get("fp") or ())[:width]] for row in rows]  # type: ignore[union-attr]
        if not all(math.isfinite(v) for prints in table for v in prints):
            drifted[name] = {"non_finite": True}
            continue
        norms = [prints[0] for prints in table if prints]
        scale = max(math.fsum(norms) / len(norms), 1e-12) if norms else 1e-12  # `spread_from_fingerprints`
        spreads = [(max(column) - min(column)) / scale for column in zip(*table)]
        if any(spread > tolerance for spread in spreads):
            drifted[name] = dict(zip(_SPREAD_NAMES, spreads))
    facts: dict[str, Any] = {}
    if prints_made:
        facts["fingerprints"] = "drift" if drifted else "agree"
        if drifted:
            facts["drift_parameters"] = sorted(drifted)
    else:
        facts["fingerprints"] = "not_compared"
        facts["fingerprints_why"] = "device" if not prints_comparable else "no_parameters"
    if signatures_made:
        facts["signatures"] = "differ" if differing else "agree"
        if differing:
            facts["signature_parameters"] = differing
    else:
        facts["signatures"] = "not_compared"
        facts["signatures_why"] = "method" if not signatures_comparable else "no_parameters"
    if left_out:
        facts["not_compared"] = left_out
    if not projection_column and projections != {None}:
        facts["projection_compared"] = False
    # The ranks' numerical settings, on a step whose fingerprints drift or signatures differ, or whose settings
    # differ (evidence only: no verdict reads them). Here, so that a judge's kept facts of a final step hold them too.
    tables = [o.get("settings") for o in observed]
    alike = all(isinstance(t, Mapping) for t in tables) and all(t is tables[0] for t in tables)
    if not alike or facts.get("fingerprints") == "drift" or facts.get("signatures") == "differ":
        settings = _settings_compared(seen)
        if facts.get("fingerprints") == "drift" or facts.get("signatures") == "differ" or settings.get("same") is False:
            facts["settings"] = settings
    return facts, drifted


REPLICA_SETTINGS_LISTED = 20  # settings a table entry's `differ` names; the rest are counted
# The settings `bitwise_expected` reads besides "no setting differs" (`manifest._TORCH_SETTINGS`'s names).
_DETERMINISTIC_SETTING = "torch.are_deterministic_algorithms_enabled()"
_WARN_ONLY_SETTING = "torch.is_deterministic_algorithms_warn_only_enabled()"
_BENCHMARK_SETTING = "torch.backends.cudnn.benchmark"
# Each distinct settings mapping an observation carries, kept once (its JSON text, keys sorted, as the key): every
# observation with the same settings holds the same object, so the comparison of a step's ranks is a test of identity
# and no observation's settings are copied again. Capped: past the cap a mapping is copied as any value is.
_SETTINGS_POOL: dict[str, Mapping[str, Any]] = {}
_SETTINGS_POOL_CAP = 1024


_SETTINGS_LAST: list[Any] = []  # the mappings pooled last (at most 8): most observations carry one of them
_SETTINGS_POOLED: set[int] = set()  # the ids of the pooled mappings, which live as long as the pool
_SETTINGS_COMPARED: dict[tuple[Any, ...], dict[str, Any]] = {}  # ranks and pooled mappings: `_settings_compared`'s answer


def _same_leaves(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Two mappings already equal by `==` hold values of the same types too (so `1`, `1.0` and `True` are told
    apart, as their JSON text is), one level of nesting down, as a settings mapping has."""
    for name, value in a.items():
        other = b[name]
        if type(value) is not type(other):
            return False
        if isinstance(value, dict) and any(type(leaf) is not type(other[key]) for key, leaf in value.items()):
            return False
    return True


def _pooled_settings(settings: Mapping[str, Any]) -> Mapping[str, Any]:
    for last in _SETTINGS_LAST:
        if settings == last and _same_leaves(settings, last):
            return last
    try:
        key = json.dumps(settings, sort_keys=True, default=repr)
    except (TypeError, ValueError):
        return copy.deepcopy(settings)
    found = _SETTINGS_POOL.get(key)
    if found is None:
        found = copy.deepcopy(dict(settings))
        if len(_SETTINGS_POOL) < _SETTINGS_POOL_CAP:
            _SETTINGS_POOL[key] = found
    if key in _SETTINGS_POOL:
        _SETTINGS_POOLED.add(id(found))
        _SETTINGS_LAST.insert(0, found)
        del _SETTINGS_LAST[8:]
    return found


def _settings_compared(members: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """The compared ranks' numerical settings at one complete step (each observation's `settings`, read by the
    capture at that step): `{"not_recorded": [ranks]}` when a rank's observation carries none (an older capture:
    never read as the same, and no `bitwise_expected`); else `{"same": true, "values": {...}}` with the one mapping
    they share, or `{"same": false, "differ": {name: {rank: entry}}}` with the first `REPLICA_SETTINGS_LISTED` names
    that differ and `differ_omitted` counting the rest, each with `bitwise_expected`. An entry is compared as the
    value it is (`_json_key`): `{"value": ...}`, or `{"not_read": why}` as any other value, and a name one rank
    lacks as null.

    `bitwise_expected` is true only when no setting differs between the ranks (the PyTorch version, the device name,
    TF32 and matmul precision among them), deterministic algorithms are on and not warn-only, and cudnn.benchmark is
    off; false otherwise. It says what the settings promise, not why replicas differ."""
    ranks = sorted(members)
    tables = {rank: members[rank].get("settings") for rank in ranks}
    missing = [rank for rank, table in tables.items() if not isinstance(table, Mapping)]
    if missing:
        return {"not_recorded": missing}
    # The same ranks holding the same pooled mappings say the same: their answer is made once and kept (it is only
    # read). A mapping not pooled is compared each time.
    key = (*ranks, *(id(table) for table in tables.values()))
    if all(id(table) in _SETTINGS_POOLED for table in tables.values()):
        if key not in _SETTINGS_COMPARED:
            if len(_SETTINGS_COMPARED) >= _SETTINGS_POOL_CAP:
                _SETTINGS_COMPARED.clear()
            _SETTINGS_COMPARED[key] = _settings_said(ranks, tables)
        return _SETTINGS_COMPARED[key]
    return _settings_said(ranks, tables)


def _settings_said(ranks: list[int], tables: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    first = tables[ranks[0]]
    differ: dict[str, dict[str, Any]] = {}
    if not all(table is first for table in tables.values()):  # the same pooled object: the same settings
        for name in sorted({str(name) for table in tables.values() for name in table}):
            values = {rank: tables[rank].get(name) for rank in ranks}
            if len({_json_key(value) for value in values.values()}) > 1:
                differ[name] = {str(rank): copy.deepcopy(value) for rank, value in values.items()}
    if differ:
        listed = list(differ)[:REPLICA_SETTINGS_LISTED]
        return {"same": False, "differ": {name: differ[name] for name in listed},
                **({"differ_omitted": len(differ) - len(listed)} if len(differ) > len(listed) else {}),
                "bitwise_expected": False}

    def value(name: str) -> Any:
        entry = first.get(name)
        return entry.get("value") if isinstance(entry, Mapping) and "value" in entry else None

    expected = value(_DETERMINISTIC_SETTING) is True and value(_WARN_ONLY_SETTING) is False and (
        value(_BENCHMARK_SETTING) is False)
    return {"same": True, "values": first, "bitwise_expected": expected}


def _settings_table(steps: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The step entries (in their order) with each one's `settings` given as its place in a table, and the table: one
    entry for each launch and group, and another at the first listed step after what the ranks' settings say changed (a
    change at a step that lists no settings is dated at the next one that does)
    (`launch`, `group`, the first `step` it holds for, then `_settings_compared`'s keys). A step entry is a new
    object: the kept shares are not changed."""
    table: list[dict[str, Any]] = []
    said_by: list[Mapping[str, Any]] = []  # what each table entry says, as given
    last: dict[tuple[Any, tuple[Any, ...]], int] = {}
    out: list[dict[str, Any]] = []
    for entry in steps:
        said = entry.get("settings")
        if not isinstance(said, Mapping):
            out.append(entry)
            continue
        key = (entry.get("launch"), tuple(entry.get("group") or ()))
        at = last.get(key)
        held = None if at is None else said_by[at]
        if held is not said and (held is None or held != said or json.dumps(held, sort_keys=True, default=repr)
                                 != json.dumps(said, sort_keys=True, default=repr)):
            table.append({"launch": entry.get("launch"), "group": list(entry.get("group") or ()), "step": entry["step"],
                          **said})
            said_by.append(said)
            at = last[key] = len(table) - 1
        out.append({**entry, "settings": at})
    return out, table


def _settings_of(replica: Mapping[str, Any], entry: Mapping[str, Any]) -> dict[str, Any] | None:
    """A step entry's settings, read through the object's table (`_settings_table`): `_settings_compared`'s keys, or
    None for an entry with none or a place the table does not hold."""
    at, table = entry.get("settings"), replica.get("settings")
    if isinstance(at, bool) or not isinstance(at, int) or not isinstance(table, list) or not 0 <= at < len(table):
        return None
    found = table[at]
    return {k: v for k, v in found.items() if k not in ("launch", "group", "step")} if isinstance(found, Mapping) else None


def _attributed_by_fingerprints(rows: Mapping[int, Mapping[str, Any]], width: int, tolerance: float) -> dict[str, Any]:
    """D1 by fingerprints for one parameter that drifted (contract 4a): `rows` are each compared
    rank's entry in `params`, `width` the compared columns (2 without the projection)."""
    ranks = sorted(rows)
    if len(ranks) == 2:
        return {"verdict": "inconclusive", "why": "two_ranks"}
    values = {rank: [_fingerprint(v) for v in list(rows[rank].get("fp") or ())[:width]] for rank in ranks}
    columns = min(len(v) for v in values.values())
    finite = [rank for rank in ranks if all(math.isfinite(v) for v in values[rank][:columns])]
    apart = {rank for rank in ranks if rank not in finite}  # a fingerprint that is not finite stands apart
    if finite and columns:
        scale = max(math.fsum(values[rank][0] for rank in finite) / len(finite), 1e-12)
        for column in range(columns):
            middle = _median([values[rank][column] for rank in finite])
            apart |= {rank for rank in finite if abs(values[rank][column] - middle) / scale > tolerance}
    if not apart:
        return {"verdict": "inconclusive", "why": "no_outlier"}
    if 2 * (len(ranks) - len(apart)) <= len(ranks):
        return {"verdict": "inconclusive", "why": "no_majority"}
    return {"verdict": "attributed", "outliers": sorted(apart)}


def _attributed_by_signatures(rows: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """D1 by signatures for one parameter whose signatures differ: one signature held by a strict
    majority names the other ranks (SCOUT's exact classifier)."""
    ranks = sorted(rows)
    if len(ranks) == 2:
        return {"verdict": "inconclusive", "why": "two_ranks"}
    held: dict[Any, list[int]] = {}
    for rank in ranks:
        held.setdefault(_json_key(rows[rank].get("sig")), []).append(rank)
    most = max(held.values(), key=len)
    if 2 * len(most) <= len(ranks):
        return {"verdict": "inconclusive", "why": "no_majority"}
    return {"verdict": "attributed", "outliers": [rank for rank in ranks if rank not in most]}


def _attribution(members: Mapping[int, Mapping[str, Any]], facts: Mapping[str, Any], where: Mapping[str, Any],
                 tolerance: float) -> list[dict[str, Any]]:
    """The attribution entries of one complete step entry (contract 4a), from the rows compared:
    one for each parameter that drifted, by fingerprints, and one for each whose signatures
    differ, by signatures. Each parameter is read on its own."""
    rows_of = {rank: (o.get("params") if isinstance(o.get("params"), Mapping) else {}) for rank, o in members.items()}
    projections = {o.get("projection") for o in members.values()}
    width = 3 if len(projections) == 1 and None not in projections else 2  # the columns `_compare_one_group` compared
    out = []
    for name in facts.get("drift_parameters") or ():
        rows = {rank: params[name] for rank, params in rows_of.items()}
        out.append({**where, "parameter": name, "by": "fingerprints", **_attributed_by_fingerprints(rows, width, tolerance)})
    for name in facts.get("signature_parameters") or ():
        rows = {rank: params[name] for rank, params in rows_of.items()}
        out.append({**where, "parameter": name, "by": "signatures", **_attributed_by_signatures(rows)})
    return out


def _replica_place(entry: Mapping[str, Any]) -> tuple[Any, ...]:
    """Contract 4's order of step entries: by step, then the rows that name no launch, then by
    launch, then by group (a group that could not be named first), a step's own entry before
    the rows set aside from it."""
    launch, group = entry.get("launch"), entry.get("group")
    return (entry["step"], launch is not None, launch or "", group is not None, list(group or ()),
            entry.get("why") == "attempt")


def _replica_judged(
    records: Iterable[Mapping[str, Any]], tolerance: float, attempt_order: Mapping[tuple[str, Any], list[Any]] | None,
) -> tuple[dict[str, Any], dict[tuple[Any, ...], dict[str, Any]]]:
    """`compare_replicas` and, by `(step, launch, group)` of each incident from observations,
    the spreads of its parameters."""
    listed = [dict(r) for r in records]
    check_one_run(listed)
    if attempt_order:
        listed = in_attempt_order(listed, attempt_order)
    return _ReplicaObservations(tolerance).feed(listed).result()


class _ReplicaObservations:
    """`_replica_judged`'s state, fed records in the order they were written: every gathered spread
    under what it covers and its step, each observation by launch and step, and the rows set aside.
    The comparison is made at `result` from what is kept, once after each change: one entry an
    observed or gathered step, so it costs the observed steps, not the records."""

    def __init__(self, tolerance: float) -> None:
        self.tolerance = tolerance
        self.legacy: list[dict[str, Any]] = []
        # Every gathered spread, kept under what it says it covers and its step (contract 5).
        self.covers: dict[tuple[Any, int], dict[str, set[str]]] = {}
        # Observations by launch and step, each rank's; and the rows of a rank's later attempt.
        self.cells: dict[tuple[Any, int], dict[int, Mapping[str, Any]]] = {}
        self.keeps: dict[tuple[str, int], Any] = {}  # (launch, rank): the attempt that keeps the launch
        self.aside: dict[tuple[str, tuple[int, ...], int], set[int]] = {}
        # Gathered spreads over the tolerance on rows whose extra_json was not read, rank by rank (`_note_unread_over`):
        # how many such rows, their lowest and highest step, and the parameters at each of the rank's lowest
        # `UNREAD_SPREAD_STEPS_KEPT` steps, with the rows there; kept only for such rows. Their scope travels only in
        # extra_json and their extra_json can replace the typed spread (`flight.row_to_record`), so they raise nothing
        # here (their `over` is empty, `_over_tolerance`) and are listed as not raised (`not_raised`, and
        # `not_raised_more` for a rank's rows past the steps kept).
        self.unread_over: dict[int, dict[str, Any]] = {}
        self.made: tuple[dict[str, Any], dict[tuple[Any, ...], dict[str, Any]]] | None = None

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_ReplicaObservations":
        tolerance, legacy, covers, cells, keeps, aside = (
            self.tolerance, self.legacy, self.covers, self.cells, self.keeps, self.aside)
        for record in records:
            observation, table = _observation(record), _held_spread_table(record)
            if observation is None and table is None:
                continue
            self.made = None
            step, rank = int(record["step"]), int(record.get("rank", 0))
            observation, table = _observation(record), _held_spread_table(record)
            if table is not None:
                over = _over_tolerance(record, tolerance)
                held = covers.setdefault((_spread_scope(record), step), {"covered": set(), "over": set()})
                # Only a held entry with values says anything of its parameter: a refused one, or `[]`,
                # covers nothing, so it cannot set aside the drift the observations show (wave AJ, A4).
                held["covered"].update(str(name) for name, values in table.items() if _spread_values(values))
                held["over"].update(over)
                lost = _over_names(table, tolerance) if _extra_json_not_read(record) else []
                if lost:
                    _note_unread_over(self.unread_over, rank, {step: set(lost)}, {step: 1}, 1, step, step)
                if observation is None:  # an old capture: judged as before, on its own (contract 6)
                    if _extra_json_not_read(record):
                        # This row's own spread, which its extra_json not read may have replaced: not judged (drift
                        # null), `not_raised` when its typed spread is over the tolerance. Its parameters are listed
                        # under `not_raised` (bounded: `UNREAD_SPREAD_STEPS_KEPT`), not here.
                        legacy.append({"rank": rank, "step": step, "drift": None,
                                       **({"not_raised": True} if lost else {}),
                                       "not_read": [{"rank": rank, "column": "extra_json", "step": step}]})
                    else:
                        legacy.append({"rank": rank, "step": step, "drift": bool(over),
                                       **({"parameters": copy.deepcopy(over)} if over else {})})
            if observation is None:
                continue
            # A copy: the caller's record is not kept (its `group`, `params` and the rest are read later). The settings
            # are pooled, not copied (`_pooled_settings`).
            observation = _observation_read(observation)
            settings = observation.pop("settings", None)
            observation = copy.deepcopy(observation)
            if isinstance(settings, Mapping):
                observation["settings"] = _pooled_settings(settings)
            elif settings is not None:
                observation["settings"] = copy.deepcopy(settings)
            launch = observation.get("launch")
            if launch is not None:
                attempt = record.get("attempt", 0)
                if keeps.setdefault((launch, rank), attempt) != attempt:
                    # This rank's later attempt under one launch read the launch an earlier start left
                    # in the store (contract 2): set aside, never paired with that start's rows.
                    group = tuple(observation.get("group") or ())
                    aside.setdefault((launch, group, step), set()).add(rank)
                    continue
            cells.setdefault((launch, step), {})[rank] = observation
        return self

    def result(self) -> tuple[dict[str, Any], dict[tuple[Any, ...], dict[str, Any]]]:
        if self.made is None:
            self.made = self._compare()
        return copy.deepcopy(self.made)

    def _cell(self, launch: Any, step: int, seen: Mapping[int, Mapping[str, Any]]) -> tuple[
            list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[tuple[Any, ...], dict[str, Any]]]:
        """One launch and step's share of `_compare`: its step entries, the incidents it raises, its attribution
        entries and the spreads of those incidents' parameters. It reads the cell's observations (`seen`) and the
        gathered spreads kept for its launch and step (`covers`), nothing else (a judge keeps each cell's share
        until one of those changes)."""
        tolerance, covers = self.tolerance, self.covers
        steps: list[dict[str, Any]] = []
        raised: list[dict[str, Any]] = []
        attribution: list[dict[str, Any]] = []
        details: dict[tuple[Any, ...], dict[str, Any]] = {}
        named = {tuple(o.get("group") or ()) for o in seen.values()}
        if launch is None:
            steps.append({"launch": None, "group": list(next(iter(named))) if len(named) == 1 else None, "step": step,
                          "coverage": "not_established", "why": "launch"})
            return steps, raised, attribution, details
        unlike = sorted(named)
        overlapping = any(set(a) & set(b) for at, a in enumerate(unlike) for b in unlike[at + 1:])
        outside = any(rank not in (o.get("group") or ()) for rank, o in seen.items())
        if overlapping or outside:
            steps.append({"launch": launch, "group": None, "step": step, "coverage": "not_established", "why": "group"})
            return steps, raised, attribution, details
        for group in unlike:
            members = {rank: o for rank, o in seen.items() if tuple(o.get("group") or ()) == group}
            entry: dict[str, Any] = {"launch": launch, "group": list(group), "step": step}
            missing = [rank for rank in group if rank not in members]
            if missing:
                steps.append({**entry, "coverage": "insufficient", "missing": missing})
                continue
            facts, drifted = _compare_one_group(members, tolerance)
            decided = covers.get(((launch, group), step), {}).get("covered", set())
            steps.append({**entry, "coverage": "complete", **({"gathered": sorted(decided)} if decided else {}), **facts})
            attribution.extend(_attribution(members, facts, {"step": step, "launch": launch, "group": list(group)}, tolerance))
            mine = [name for name in facts.get("drift_parameters", ()) if name not in decided]
            if mine:  # a gathered spread of this launch, group and step decides the parameters it holds
                raised.append({"step": step, "parameters": mine, "source": "replica", "launch": launch, "group": list(group)})
                details[(step, launch, group)] = {name: drifted[name] for name in mine}
        return steps, raised, attribution, details

    def _compare(self) -> tuple[dict[str, Any], dict[tuple[Any, ...], dict[str, Any]]]:
        tolerance, legacy, covers, aside = self.tolerance, self.legacy, self.covers, self.aside
        steps: list[dict[str, Any]] = []
        raised: list[dict[str, Any]] = []
        attribution: list[dict[str, Any]] = []
        details: dict[tuple[Any, ...], dict[str, Any]] = {}
        for (launch, step), seen in self.cells.items():
            cell_steps, cell_raised, cell_attribution, cell_details = self._cell(launch, step, seen)
            steps.extend(cell_steps)
            raised.extend(cell_raised)
            attribution.extend(cell_attribution)
            details.update(cell_details)
        for (launch, group, step), ranks in aside.items():
            steps.append({"launch": launch, "group": list(group), "step": step, "coverage": "not_established",
                          "why": "attempt", "ranks": sorted(ranks)})
        for (scope, step), held in covers.items():
            if held["over"]:
                raised.append({"step": step, "parameters": sorted(held["over"]), "source": "replica_spread",
                               **({"launch": scope[0], "group": list(scope[1])} if scope else {})})
        steps.sort(key=_replica_place)
        steps, table = _settings_table(steps)
        raised.sort(key=lambda i: (i["step"], i["source"], i.get("launch") or "", list(i.get("group") or ())))
        attribution.sort(key=lambda e: (e["step"], e["launch"], e["group"], e["parameter"], e["by"]))
        by_step: dict[int, dict[int, set[str]]] = {}
        more = []
        for rank, held in sorted(self.unread_over.items()):
            for step, names in held["steps"].items():
                by_step.setdefault(step, {})[rank] = names
            listed = sum(held["rows"].values())
            if held["count"] > listed:  # rows past the lowest steps kept: counted, with the rank's first and last step
                more.append({"rank": rank, "source": "replica_spread", "rows": held["count"], "rows_listed": listed,
                             "first_step": held["first"], "last_step": held["last"]})
        not_raised = [
            {"step": step, "parameters": sorted(set().union(*by_rank.values())), "source": "replica_spread",
             "scope_lost": True,
             "not_read": [{"rank": rank, "column": "extra_json", "step": step} for rank in sorted(by_rank)]}
            for step, by_rank in sorted(by_step.items()) if by_rank]
        return {"steps": steps, "replica_drift": raised, **({"legacy": legacy} if legacy else {}),
                **({"attribution": attribution} if attribution else {}),
                **({"settings": table} if table else {}),
                **({"not_raised": not_raised} if not_raised else {}),
                **({"not_raised_more": more} if more else {})}, details


def compare_replicas(
    records: Iterable[Mapping[str, Any]],
    *,
    tolerance: float = DRIFT_TOLERANCE,
    attempt_order: Mapping[tuple[str, Any], list[Any]] | None = None,
) -> dict[str, Any]:
    """Compare the ranks' replica observations of one run (REPLICA_OBSERVATION_CONTRACT.md,
    sections 2 to 6): `{"steps": [...], "replica_drift": [...]}`, with `legacy` when a record
    holds a gathered spread and no observation, each spelled as the contract's word table
    (section 5) and the fixtures spell them. The server writes the same lists under `replica`
    in a run's `watchdog.json`, with `v` and `tolerance` (contract 8).

    `records` are one run's (`ValueError` otherwise), of any number of ranks. Their order across
    ranks does not matter: the records of several rank files can be given file by file or
    interleaved. Only each rank's own order does, since the first attempt of a rank under a
    launch keeps the launch and a later one's rows are set aside (contract 2): it is contract 1's
    order of the rank's attempts. For a rank in one local file that is the order of its lines;
    for a store, its parts in stored attempt order (`load_records`); for a rank in several local
    files, give `attempt_order` (`attempt_order_across` of that rank's files), which puts each
    rank's attempts in that order first (`in_attempt_order`). Give every record written, not
    `resolve_attempts`' (a later attempt's rollback leaves out rows a restart needs here).

    A gathered spread (`replica_spread`) is judged on its own record by today's rule
    (`detect_replica_drift`) wherever it is. It decides a step's comparison only for the
    parameters it holds and only when its `replica_spread_scope` names that step's launch and
    group.

    `attribution` (contract 4a, D1), a list present only when it has an entry, says for each
    complete step where the ranks differ on a parameter which ranks stand apart from a strict
    majority, by fingerprints for each parameter that drifted and by signatures for each whose
    signatures differ, or why none can be named (`two_ranks`, `no_majority`, `no_outlier`). It
    describes a difference and raises nothing: `replica_drift` is the same with or without it."""
    return _replica_judged(records, tolerance, attempt_order)[0]


def _replica_object(result: Mapping[str, Any], tolerance: float) -> dict[str, Any]:
    """The result as the server carries it in `watchdog.json` (contract 8)."""
    return {"v": 1, "tolerance": tolerance, **result}


# What a server's `ranks_unknown` reason holds when its reports come from a judge, or would: "--no-detect" (a
# server of protocol 5 or before started without its own detectors: "this server runs with --no-detect"), and "its
# reports come from the judge", which each later sentence starts with (protocol 5 with the judge's intake on:
# "... which has given none current for them"; protocol 6 with no judge attached: "..., and no judge has reported a
# current one for them: python -m tensorquill serve starts this server with its judge"; protocol 6 with one
# attached: "..., which has not yet reported a current one for them").
_NO_JUDGE_WORDS = ("--no-detect", "its reports come from the judge")


def _status_says_no_judge(status: Mapping[str, Any]) -> bool:
    """Whether the server's status says its ranks' reports and the ranks' comparison come from a judge (or would,
    for a server with no detectors of its own). The status has no key for it; its `run_state` says it in words,
    on the reason for the ranks without a current report (`ranks_unknown`, `watchdog.rs`; `_NO_JUDGE_WORDS`).
    A server older than `run_state`, or one with no unjudged rank, does not say."""
    state = status.get("run_state")
    reasons = state.get("reasons") if isinstance(state, Mapping) else None
    return any(isinstance(reason, Mapping) and reason.get("code") == "ranks_unknown"
               and any(words in str(reason.get("detail") or "") for words in _NO_JUDGE_WORDS)
               for reason in reasons or ())


def _replica_from_status(status: Mapping[str, Any] | None) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """The server's cross-rank result from its status (`replica` at the top level of
    `watchdog.json`, contract 8), or why there is none: `(object, None)` or `(None, not_stated)`.
    `(None, None)` when there is no status, which the view already says.

    The object comes from the judge (`python -m tensorquill serve`), which hands it to the server after any
    rank's rows change; the server writes it into every status. So a status without the key is from a server
    no judge has given one, or from one older than the comparison (contract 8: the first must not be called the
    second). The words say which when the status says its reports come from a judge (`_status_says_no_judge`),
    and both otherwise."""
    if status is None:
        return None, None
    found = status.get("replica")
    if found is None:
        why = ("no judge has given this server the ranks' comparison yet (python -m tensorquill serve runs the judge"
               " beside the server)" if _status_says_no_judge(status)
               else "no judge has given this server the ranks' comparison, or the server is an older"
                    " tensorquill-server")
        return None, {"code": "status_without_replica",
                      "detail": f"the server's status has no `replica` result ({why}): the ranks' replica observations"
                                " are not compared here"}
    if isinstance(found, Mapping) and found.get("not_made"):
        # A judge that could not hand the comparison over (its object over the intake's cap) says so, and why.
        return None, {"code": "status_replica_not_made",
                      "detail": f"the ranks' replica comparison was not made ({found['not_made']}): the ranks' replica"
                                " observations are not compared here"}
    if (not isinstance(found, Mapping) or not isinstance(found.get("steps"), list)
            or not isinstance(found.get("replica_drift"), list) or _finite(found.get("tolerance")) is None):
        return None, {"code": "status_replica_unreadable",
                      "detail": "the server's status has a `replica` value without the `steps` and `replica_drift`"
                                " lists and a finite `tolerance`: the ranks' replica observations are not compared here"}
    return dict(found), None


def _replica_step_compared(entry: Mapping[str, Any]) -> bool:
    """Whether a step entry checked the kind: every rank sent an observation and fingerprints were
    compared, or a gathered spread of that launch, group and step decides some parameters."""
    return entry.get("coverage") == "complete" and (entry.get("fingerprints") in ("agree", "drift")
                                                    or bool(entry.get("gathered")))


def _replica_gap(entry: Mapping[str, Any]) -> dict[str, Any]:
    """A step entry that did not check the kind, with why: the missing ranks, why the records
    cannot say who is compared, or why nothing was compared."""
    gap = {key: entry.get(key) for key in ("step", "launch", "group", "coverage")}
    for key in ("missing", "why", "ranks", "fingerprints_why"):
        if key in entry:
            gap[key] = entry[key]
    return gap


def replica_kind_check(
    check: Mapping[str, Any], replica: Mapping[str, Any], *, all_ranks: bool, records: int | None = None,
    held_ranks: Iterable[int] = (),
) -> dict[str, Any]:
    """The `replica_drift` entry of `kind_checks` where replica observations were read: `check` is
    the entry counted from gathered spreads (`kind_checks`, or a server's report), `replica` the
    cross-rank result (`compare_replicas`, or the server's object).

    The kind is `checked` when a step compared fingerprints (or a gathered spread of its launch,
    group and step decides it), or when a gathered spread was judged on its own record, as
    before. A step whose coverage is `insufficient` or `not_established`, or `complete` with
    nothing compared, does not read as checked: `coverage` lists those steps, the latest
    `REPLICA_NOT_COMPARED_LISTED` with the count of the rest, each with why, and names the
    ranks missing from any of them under `missing_ranks`. With no step compared and no spread,
    one rank's evidence calls the kind `not_configured` (a comparison across ranks, as the two
    other cross-rank kinds are there), and an all-ranks view `unavailable`, with
    `check: "replica_coverage"` and the reason; but a run whose every step entry is a group of
    one rank is `not_configured` in either, as one rank alone is for the other cross-rank kinds
    (`_cross_rank_check`). A result with no step entry at all (a run without observations, or
    before its first scheduled step) leaves `check` as it is. `signatures_differ` lists the steps
    where signatures differ: evidence only, which raises nothing (contract 5). `records` is how
    many records carried an observation or a spread; `held_ranks`, the ranks of a file that one
    rank's evidence was picked from (`ranks_in_source`), lets `detail` tell a rank left out of
    the evidence from one that sent nothing."""
    steps = [entry for entry in replica.get("steps") or () if isinstance(entry, Mapping)]
    if not steps:
        return dict(check)
    compared = [entry for entry in steps if _replica_step_compared(entry)]
    gaps = [_replica_gap(entry) for entry in steps if not _replica_step_compared(entry)]
    missing = sorted({rank for gap in gaps for rank in gap.get("missing") or ()})
    differ = [{"step": e.get("step"), "launch": e.get("launch"), "group": e.get("group"),
               "parameters": list(e.get("signature_parameters") or ())} for e in steps if e.get("signatures") == "differ"]
    alone = all(gap.get("fingerprints_why") == "one_rank" for gap in gaps)
    # A record's extra_json not read (a store's `columns_not_read`) left the kind not judged on it, whatever the
    # observations compared show: it stays `unavailable`, with its own check and reason.
    not_read = check.get("value") == "unavailable" and check.get("check") == COLUMNS_NOT_READ_CHECK
    if not_read:
        value = "unavailable"
    elif compared or check.get("value") == "checked":
        value = "checked"
    else:
        value = "unavailable" if all_ranks and not alone else "not_configured"
    held = gaps[-REPLICA_NOT_COMPARED_LISTED:]
    coverage = {
        "steps": len(steps), "compared": len(compared),
        **({"missing_ranks": missing} if missing else {}),
        **({"not_compared": held} if held else {}),
        **({"not_compared_omitted": len(gaps) - len(held)} if len(gaps) > len(held) else {}),
    }
    if not all_ranks and value != "checked":
        held = set(held_ranks)
        left, absent = [r for r in missing if r in held], [r for r in missing if r not in held]
        coverage["detail"] = (
            "one rank's records: the ranks' replica observations are compared across ranks, in the all-ranks view"
            + (f"; rank{'s' if len(left) != 1 else ''} {_rank_ranges(left, 8)} {'are' if len(left) != 1 else 'is'} in"
               " the source and not judged in this rank's evidence" if left else "")
            + (f"; no observation of rank{'s' if len(absent) != 1 else ''} {_rank_ranges(absent, 8)} is in the"
               " records read" if absent else ""))
    out: dict[str, Any] = {
        "value": value,
        **({"records": records} if records is not None else
           {k: check[k] for k in ("records",) if k in check}),
        **{k: check[k] for k in ("records_needed",) if k in check},
        "enough_history": value == "checked",
        **{k: check[k] for k in ("needs",) if k in check},
        **_noted("replica_drift", value),
    }
    if not_read:
        out["check"], out["reason"] = check.get("check"), check.get("reason")
    elif value == "unavailable":
        out["check"] = "replica_coverage"
        out["reason"] = _replica_reason(coverage)
    elif value == "not_configured" and alone:
        out["note"] = NO_PEER_WORDS
    out["coverage"] = coverage
    if differ:
        out["signatures_differ"] = differ[-REPLICA_NOT_COMPARED_LISTED:]
    return out


def _replica_reason(coverage: Mapping[str, Any]) -> str:
    missing = coverage.get("missing_ranks") or ()
    if not coverage.get("steps"):
        return "no step of the ranks' replica observations is listed yet"
    said = f"none of the {coverage['steps']} replica step entries compared fingerprints"
    return said + (f": rank{'s' if len(missing) != 1 else ''} {_rank_ranges(missing, 8)} sent no observation"
                   " for the steps listed" if missing else "")


def replica_not_checked(check: Mapping[str, Any]) -> dict[str, Any] | None:
    """The `not_checked` entry for a `replica_drift` kind check that is `unavailable` for want of
    coverage (`replica_kind_check` in an all-ranks view), so the run reads `degraded` as for any
    kind that could not be judged; None otherwise."""
    if check.get("value") != "unavailable" or check.get("check") != "replica_coverage":
        return None
    return {"check": "replica_coverage", "kinds": ["replica_drift"], "reason": check.get("reason")}


def _replica_incident(
    replica: Mapping[str, Any], details: Mapping[tuple[Any, ...], Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """The first incident the ranks' observations raise (`source: "replica"`), as evidence lists an
    incident: `parameters` by name (with the spreads and `non_finite` where they were computed
    here; empty from the server's object), the `tolerance`, the `launch` and `group` compared.
    One incident for the kind, as each detector gives its first; every one is in the result's
    `replica_drift`. When a gathered spread also shows drift on that step, it is named under
    `also` with its source: the two cannot be shown to be one comparison (contract 5)."""
    raised = [i for i in replica.get("replica_drift") or () if isinstance(i, Mapping)]
    first = next((i for i in raised if i.get("source") == "replica"), None)
    if first is None:
        return None
    group = list(first.get("group") or ())
    spreads = (details or {}).get((first.get("step"), first.get("launch"), tuple(group))) or {}
    also = [{key: i[key] for key in ("source", "parameters", "launch", "group") if key in i}
            for i in raised if i is not first and i.get("step") == first.get("step")]
    # The ranks named, by the fingerprints' reading only (contract 4a): they raised it. The
    # signatures' reading stays in the result's `attribution`, as evidence.
    names = [str(name) for name in first.get("parameters") or ()]
    attributed = [dict(e) for e in replica.get("attribution") or ()
                  if isinstance(e, Mapping) and e.get("by") == "fingerprints" and e.get("step") == first.get("step")
                  and e.get("launch") == first.get("launch") and list(e.get("group") or ()) == group
                  and str(e.get("parameter")) in names]
    # The ranks' numerical settings at that step, read through the object's table from its step entry (evidence only:
    # the verdict is the fingerprints'). An object made before the settings were compared has none, and the incident
    # says nothing.
    entry = next((e for e in replica.get("steps") or () if isinstance(e, Mapping) and e.get("coverage") == "complete"
                  and e.get("step") == first.get("step") and e.get("launch") == first.get("launch")
                  and list(e.get("group") or ()) == group), None)
    said = _settings_of(replica, entry) if entry is not None else None
    return {
        "kind": "replica_drift", "step": first.get("step"), "tolerance": replica.get("tolerance"),
        "parameters": {name: dict(spreads.get(name) or {}) for name in names},
        "source": "replica", "launch": first.get("launch"), "group": group,
        **({"attribution": attributed} if attributed else {}),
        **({"also": also} if also else {}),
        **({"numerical_settings": {k: copy.deepcopy(v) for k, v in said.items() if k != "bitwise_expected"}}
           if said is not None else {}),
        **({"bitwise_expected": said["bitwise_expected"]} if said is not None and "bitwise_expected" in said else {}),
    }


def replica_line(evidence: Mapping[str, Any]) -> str | None:
    """One line on the ranks' replica observations for a summary: how many steps were compared,
    the steps that were not and the ranks missing from them, and the steps whose signatures
    differ (evidence, not an incident). None for evidence without a result. A status without one
    (`replica_not_stated`) gets no line: the view cannot tell whether any rank recorded an
    observation, so the line would be on every run of an older server or one no judge has given
    the comparison; the key says it."""
    check = (evidence.get("kind_checks") or {}).get("replica_drift")
    if not isinstance(evidence.get("replica"), Mapping) or not isinstance(check, Mapping):
        return None
    # A judge that is making the comparison again shows the last one it made meanwhile (`replica_note`).
    again = (f" {evidence['replica_note']['detail'][0].upper()}{evidence['replica_note']['detail'][1:]}."
             if isinstance(evidence.get("replica_note"), Mapping) and evidence["replica_note"].get("detail") else "")
    coverage = check.get("coverage")
    if not isinstance(coverage, Mapping):  # a result with no step entry yet
        return again.strip() or None
    line = f"Replica observations: {coverage.get('compared', 0)} of {coverage.get('steps', 0)} step entries compared"
    gaps = coverage.get("not_compared") or ()
    if gaps:
        last = gaps[-1]
        line += (f"; not compared at {len(gaps) + int(coverage.get('not_compared_omitted') or 0)}, the latest step"
                 f" {last.get('step')} ({last.get('coverage')}"
                 + (f", missing rank{'s' if len(last['missing']) != 1 else ''} {_rank_ranges(last['missing'], 8)}"
                    if last.get("missing") else f", {last.get('why') or last.get('fingerprints_why')}") + ")")
    differ = check.get("signatures_differ") or ()
    if differ:
        line += (f"; signatures differ at step {differ[-1]['step']} on {', '.join(differ[-1]['parameters'][:3])}"
                 " (evidence only: fingerprints decide drift)")
    unlike = [(entry, said) for entry in evidence["replica"].get("steps") or () if isinstance(entry, Mapping)
              and (said := _settings_of(evidence["replica"], entry)) is not None and said.get("same") is False]
    if unlike:
        named = [str(name) for name in unlike[-1][1].get("differ") or ()]
        line += (f"; the ranks' numerical settings differ at {len(unlike)} step entr{'ies' if len(unlike) != 1 else 'y'},"
                 f" the latest step {unlike[-1][0].get('step')} on {', '.join(named[:3])}"
                 + (f" and {len(named) - 3} more" if len(named) > 3 else "") + " (evidence only)")
    return line + "." + again


def replica_across_ranks(
    records: Iterable[Mapping[str, Any]],
    *,
    tolerance: float = DRIFT_TOLERANCE,
    attempt_order: Mapping[tuple[str, Any], list[Any]] | None = None,
) -> dict[str, Any] | None:
    """The cross-rank result of a run's local rank files, as the server carries it (`v`,
    `tolerance`, and `compare_replicas`' lists), for `combine_rank_evidence(replica=...)`; None
    when no record holds an observation. `records` are every rank's records as written, in the
    order `compare_replicas` takes."""
    listed = [dict(r) for r in records]
    if not any(_observation(r) is not None for r in listed):
        return None
    return _replica_object(compare_replicas(listed, tolerance=tolerance, attempt_order=attempt_order), tolerance)


def _fold_replica(
    evidence: dict[str, Any], replica: Mapping[str, Any] | None, not_stated: Mapping[str, Any] | None,
    run_incidents: list[dict[str, Any]], not_checked: list[dict[str, Any]],
    details: Mapping[tuple[Any, ...], Mapping[str, Any]] | None = None,
) -> None:
    """Put a cross-rank replica result into an all-ranks evidence: the result under `replica`, its
    first incident from observations among `run_incidents`, the `replica_drift` entry of
    `kind_checks` from it (`replica_kind_check`), and, when no step could be compared, a
    `not_checked` entry. With no result, `not_stated` says why under `replica_not_stated`."""
    if replica is None:
        if not_stated is not None:
            evidence["replica_not_stated"] = dict(not_stated)
        return
    # The view's copy leaves out the judge's whole lists of what a row not read held back: every one stays in the
    # run's status, and the view says how many with the first few (`_withheld_summary`, under the kind's entry).
    evidence["replica"] = {k: v for k, v in replica.items() if k not in ("not_raised", "not_compared_unread")}
    if replica.get("remake_pending") is True:
        # The judge is making the comparison again from every rank's parts, and sent the last one it made meanwhile.
        covers = replica.get("covers") if isinstance(replica.get("covers"), Mapping) else {}
        through = ", ".join(f"rank {rank} step {at[1]} of attempt {at[0]}" for rank, at in sorted(
            covers.items(), key=lambda item: str(item[0])) if isinstance(at, list) and len(at) == 2)
        evidence["replica_note"] = {
            "code": "status_replica_remake_pending",
            "detail": "the ranks' replica comparison is being made again from every rank's parts; the one shown is"
                      f" the last made{f', through {through}' if through else ''}"}
    found = _replica_incident(replica, details)
    if found is not None:
        run_incidents.append(found)
    checks = evidence.get("kind_checks")
    if isinstance(checks, dict) and isinstance(checks.get("replica_drift"), Mapping):
        checks["replica_drift"] = replica_kind_check(checks["replica_drift"], replica, all_ranks=True)
        unread = _cross_unread({"replica": replica}, "extra_json")
        value = checks["replica_drift"].get("value")
        if unread and (value in ("checked", "unavailable") or (value == "not_configured" and replica.get("steps"))):
            # A rank whose observations or gathered spreads' scope could not be read on some steps (its extra_json)
            # was not compared there, whatever the steps that were compared show: not "sent no observation".
            checks["replica_drift"] = _cross_unread_check("replica_drift", "extra_json", checks["replica_drift"], unread)
            withheld = _withheld_summary(replica)
            if withheld is not None:
                # Bounded (`NOT_RAISED_LISTED`); in words once, in the kind's `not_checked` entry.
                checks["replica_drift"]["not_raised"] = withheld
        gap = replica_not_checked(checks["replica_drift"])
        if gap is not None:
            not_checked.append(gap)
