"""What was checked: every kind's value in `kind_checks` and the counts behind it (`input_counts`,
`kind_checks`, `other_kind_checks`, `checked_where_reported`, `kind_history`, `checked_counts`,
`checked_line`), the columns of a stored row that could not be read and the kinds they leave unjudged
(`_ColumnsUnread`, `_cross_unread_check`), liveness not checked, the checkpoint tensors block and the entry for a
record that could not be read (`_unread_entry`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`,
`evidence_kinds`, `evidence_moe`, `evidence_steps`. It must not import `evidence`, nor a module after it in the
order `evidence.py`'s docstring gives.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from .flight import COLUMNS_NOT_READ, JSON_OBJECT_COLUMNS, ColumnsNotRead
from .identity import MalformedRecordError
from .data_checks import CHANGES_LISTED, _hash as _batch_hash, _int as _data_int, has_loss_mask_stats
from .evidence_system import _number as _finite
from .evidence_common import (
    STARVE_WINDOW, UNREAD_SPREAD_STEPS_KEPT, UPDATE_WINDOW, _carried, _gradient_key, _held_spread_table,
    _held_update_sizes, _object, _rank_ranges, _router_total, _unchanged_names, layer_entries,
)
from .evidence_kinds import (
    COLUMN_KINDS, INCIDENT_CLASSES, INPUT_NEEDS, KIND_CHECK_VALUES, KIND_INPUTS, RECORDS_NEEDED, SERVER_KINDS,
    _CHECK_KINDS,
)
from .evidence_moe import (
    ENTROPY_CHECK, MOE_ROUTING_CHECK, MOE_START_GRACE, _RoutingEntropy, _entropy_refusals, _router_sizes,
)
from .evidence_steps import _lr_values, skipped_by


COLUMNS_NOT_READ_CHECK = "columns_not_read"


class _ColumnsUnread:
    """For each JSON-text column a record's mark names (`flight.ColumnsNotRead`, set only by the store's reader),
    how many records it was not read on, their lowest and highest step, and the reason on the lowest step (the
    first of them in the order fed). A `RankJudge` keeps two: one fed every row of every attempt in the order
    written, which is what the resume rules and the replica observations read (a row a later attempt rolled back
    among them), and one fed the records that count; the rows that do not count are the difference. A
    `columns_not_read` key of any other type (a `.jsonl` line written with that key) is not read."""

    __slots__ = ("columns",)

    def __init__(self) -> None:
        self.columns: dict[str, list[Any]] = {}  # column -> [records, lowest step, highest step, why]

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_ColumnsUnread":
        columns = self.columns
        for record in records:
            mark = record.get(COLUMNS_NOT_READ)
            if not isinstance(mark, ColumnsNotRead):
                continue
            step = int(record["step"])
            for column, why in mark.items():
                seen = columns.get(column)
                if seen is None:
                    columns[column] = [1, step, step, str(why)]
                    continue
                seen[0] += 1
                if step < seen[1]:
                    seen[1], seen[3] = step, str(why)
                seen[2] = max(seen[2], step)
        return self

    def entries(self, counted: "_ColumnsUnread | None" = None) -> list[dict[str, Any]]:
        """The `columns_not_read` entries of `not_checked`, one a column, in `JSON_OBJECT_COLUMNS`' order, from
        this one fed every row; `counted`, fed the records that count, gives how many were on the other rows
        (`replaced_records`)."""
        out = []
        for column in sorted(self.columns, key=lambda c: (JSON_OBJECT_COLUMNS.index(c) if c in JSON_OBJECT_COLUMNS
                                                          else len(JSON_OBJECT_COLUMNS), c)):
            count, first, last, why = self.columns[column]
            replaced = count - (counted.columns[column][0] if counted is not None and column in counted.columns else 0)
            kinds = list(COLUMN_KINDS.get(column, ()))
            where = f"step {first}" if first == last else f"steps {first} to {last}"
            if replaced:
                rows = "a row that does" if replaced == 1 else "rows that do"
                where += (f"; {'' if replaced == count else f'{replaced} of them '}on {rows} not count (rolled back"
                          " by a later attempt, or written again), which the resume rules and the replica comparison"
                          " read")
            out.append({
                "check": COLUMNS_NOT_READ_CHECK, "column": column, "kinds": kinds, "records": count,
                "replaced_records": replaced, "first_step": first, "last_step": last,
                "reason": (f"{column} was stored but could not be read on {count} record{'s' if count != 1 else ''}"
                           f" ({where}; the first: {why}), so {', '.join(kinds) or 'no kind'} could not be judged"
                           f" on {'it' if count == 1 else 'them'}"),
            })
        return out


# The stored columns the cross-rank comparisons read, with the kind each makes from them: a rank's batches travel in
# data_json (`duplicate_batches`), its replica observations in extra_json (`replica_drift`, the ranks' comparison).
# The judge counts, for each rank, the records whose column it could not read (`judge.RankCross`), and the
# cross-rank object carries them under `replica`'s `columns_not_read`, rank to column to `{"records",
# "first_step", "last_step", "kinds"}` (the intake takes the cross-rank object's three keys only; `replica` may
# hold more). Readers then call that kind not checked (`_cross_unread_check`).
CROSS_RANK_COLUMNS: dict[str, str] = {"data_json": "duplicate_batches", "extra_json": "replica_drift"}


def _cross_unread(status: Mapping[str, Any] | None, column: str) -> dict[int, Mapping[str, Any]]:
    """The ranks whose `column` the judge could not read on some records, from the status's cross-rank object
    (`CROSS_RANK_COLUMNS`), each with its count and steps."""
    replica = status.get("replica") if isinstance(status, Mapping) else None
    held = replica.get("columns_not_read") if isinstance(replica, Mapping) else None
    found: dict[int, Mapping[str, Any]] = {}
    for rank, columns in (held.items() if isinstance(held, Mapping) else ()):
        if isinstance(columns, Mapping) and isinstance(columns.get(column), Mapping) and str(rank).isdigit():
            found[int(rank)] = columns[column]
    return found


def _cross_unread_check(kind: str, column: str, check: Mapping[str, Any],
                        unread: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """`check`, a cross-rank kind's entry, made `unavailable`: some rank's `column` could not be read on records
    that kind compares, so those steps were not compared with the other ranks'."""
    ranks = sorted(unread)
    said = []
    for rank in ranks:
        held = unread[rank]
        count, first, last = held.get("records"), held.get("first_step"), held.get("last_step")
        if isinstance(count, int) and isinstance(first, int) and isinstance(last, int):
            where = f"step {first}" if first == last else f"steps {first} to {last}"
            said.append(f"rank {rank} on {count} record{'s' if count != 1 else ''} ({where})")
        else:
            said.append(f"rank {rank}")
    many = len(ranks) != 1
    return {"value": "unavailable", "enough_history": False,
            **{k: v for k, v in check.items() if k not in ("value", "enough_history", "check", "reason")},
            "check": COLUMNS_NOT_READ_CHECK,
            "reason": (f"{column} was stored but could not be read for {'; '.join(said)}, so {kind} did not compare"
                       f" {'those ranks' if many else 'that rank'} with the others on those steps"),
            "not_read_ranks": ranks}


# How many of the judge's drifts not raised, and of the steps it left not compared, for a row not read, a view lists,
# each with at most `NOT_READ_ROWS_LISTED` of its rows: the rest are counted, with their first and last step, and every
# one stays in the run's status (`replica`'s `not_raised` and `not_compared_unread`), as `REPLICA_NOT_COMPARED_LISTED`
# bounds the steps not compared.
NOT_RAISED_LISTED = 5
NOT_READ_ROWS_LISTED = 3
_WHOLE_LISTS = "the run's status (watchdog.json), under replica's not_raised and not_compared_unread"


def _withheld_summary(replica: Mapping[str, Any]) -> dict[str, Any] | None:
    """What a view keeps of the judge's drifts not raised (`replica`'s `not_raised`) and steps left not compared
    (`not_compared_unread`) for a row not read (`judge._hold_back`): for each, how many, the first and last step, and
    the first `NOT_RAISED_LISTED` entries with at most `NOT_READ_ROWS_LISTED` rows each; and where every one is.
    None when there is neither."""
    out: dict[str, Any] = {}
    for key, source in (("not_raised", "not_raised"), ("not_compared", "not_compared_unread")):
        entries = [e for e in replica.get(source) or () if isinstance(e, Mapping)]
        if not entries:
            continue
        steps = [e["step"] for e in entries if isinstance(e.get("step"), int) and not isinstance(e.get("step"), bool)]
        listed = []
        for entry in entries[:NOT_RAISED_LISTED]:
            rows = [dict(r) for r in entry.get("not_read") or () if isinstance(r, Mapping)]
            group = entry.get("group") if isinstance(entry.get("group"), list) else None
            listed.append({
                "step": entry.get("step"), "launch": entry.get("launch"),
                "group": group[:16] if group is not None else None,
                **({"group_size": len(group)} if group is not None and len(group) > 16 else {}),
                **({"coverage": entry["coverage"]} if "coverage" in entry else {}),
                **({"source": entry["source"]} if "source" in entry else {}),
                **({"parameters": [str(p) for p in entry["parameters"][:NOT_READ_ROWS_LISTED]]}
                   if entry.get("source") == "replica_spread" and isinstance(entry.get("parameters"), list) else {}),
                **({"scope_lost": True} if entry.get("scope_lost") else {}),
                "not_read": rows[:NOT_READ_ROWS_LISTED],
                **({"not_read_count": len(rows)} if len(rows) > NOT_READ_ROWS_LISTED else {}),
            })
        spreads = sum(1 for e in entries if e.get("source") == "replica_spread")
        rest = [e["step"] for e in entries[NOT_RAISED_LISTED:] if isinstance(e.get("step"), int)
                and not isinstance(e.get("step"), bool)]
        out[key] = {"count": len(entries), "first_step": min(steps) if steps else None,
                    "last_step": max(steps) if steps else None, "listed": listed,
                    **({"spreads": spreads} if spreads else {}),
                    **({"more_first_step": min(rest), "more_last_step": max(rest)} if rest else {})}
    # A rank's rows with a gathered spread not raised past the lowest steps the object lists (`not_raised_more`):
    # counted in rows, apart from the entries above (which count steps), with their first and last step.
    extra, first, last, of = 0, [], [], []
    for more in replica.get("not_raised_more") or ():
        if not isinstance(more, Mapping):
            continue
        rows, listed = more.get("rows"), more.get("rows_listed")
        if not all(isinstance(n, int) and not isinstance(n, bool) for n in (rows, listed)) or rows <= listed:
            continue
        extra += rows - listed
        of.append(more.get("rank"))
        first += [more["first_step"]] if isinstance(more.get("first_step"), int) else []
        last += [more["last_step"]] if isinstance(more.get("last_step"), int) else []
    if extra:
        out["spread_rows_more"] = {"rows": extra, "ranks": len(of), "first_step": min(first) if first else None,
                                   "last_step": max(last) if last else None}
    if not out:
        return None
    # Where a rank's rows of spreads not raised went past the steps the status lists (`UNREAD_SPREAD_STEPS_KEPT`).
    counted = (f", but for a rank's gathered spreads past its lowest {UNREAD_SPREAD_STEPS_KEPT} steps listed, which it"
               " counts under not_raised_more")
    out["whole_lists"] = _WHOLE_LISTS + (counted if "spread_rows_more" in out else "")
    return out


def _withheld_words(summary: Mapping[str, Any]) -> str:
    """`_withheld_summary` in words, bounded as it is: each difference listed, at which step and between which ranks,
    and the rows that withheld it; each step listed left not compared; how many more, and where every one is."""
    said = []

    def rows(entry: Mapping[str, Any]) -> str:
        found = "; ".join(f"rank {r.get('rank')}'s {r.get('column')} could not be read at step {r.get('step')}"
                          for r in entry.get("not_read") or ())
        more = int(entry.get("not_read_count") or 0) - len(entry.get("not_read") or ())
        return (found or "a row its comparison reads could not be read") + (f" (and {more} more rows)" if more > 0 else "")

    def ranks(entry: Mapping[str, Any]) -> str:
        group = [r for r in entry.get("group") or () if isinstance(r, int)]
        text = _rank_ranges(group, 8) if group else "not known"
        return text + (f" (of {entry['group_size']})" if entry.get("group_size") else "")

    held = summary.get("not_raised") or {}
    for entry in held.get("listed") or ():
        if entry.get("source") == "replica_spread":
            names = ", ".join(entry.get("parameters") or ()) or "some parameter"
            said.append(f"a gathered spread over the tolerance ({names}) was seen at step {entry.get('step')} and not"
                        f" raised, because {rows(entry)}"
                        + (": that column holds the spread's scope and can replace it, so a scope may have been lost"
                           if entry.get("scope_lost") else ""))
            continue
        said.append(f"a difference between ranks {ranks(entry)} was seen at step {entry.get('step')} and not raised,"
                    f" because {rows(entry)}")
    def more(block: Mapping[str, Any], one: str, many: str) -> str:
        count = block["count"] - len(block.get("listed") or ())
        first, last = block.get("more_first_step"), block.get("more_last_step")
        where = f" at step {first}" if first == last else f" between steps {first} and {last}"
        return f"{count} more {one if count == 1 else many} for a row not read{where if first is not None else ''}"

    if held and held["count"] > len(held.get("listed") or ()):
        said.append(more(held, "drift was not raised", "drifts were not raised"))
    spread_rows = summary.get("spread_rows_more") or {}
    if spread_rows.get("rows"):
        first, last = spread_rows.get("first_step"), spread_rows.get("last_step")
        where = "" if first is None else f" at step {first}" if first == last else f" between steps {first} and {last}"
        count, of = spread_rows["rows"], spread_rows.get("ranks")
        said.append(f"{count} more {'row' if count == 1 else 'rows'} of {of} {'rank' if of == 1 else 'ranks'} held a"
                    f" gathered spread over the tolerance not raised for a row not read, past the first"
                    f" {UNREAD_SPREAD_STEPS_KEPT} steps of each rank listed (of such rows{where})")
    left = summary.get("not_compared") or {}
    for entry in left.get("listed") or ():
        said.append(f"the observations of ranks {ranks(entry)} at step {entry.get('step')} were left"
                    f" {str(entry.get('coverage') or 'not compared').replace('_', ' ')}, because {rows(entry)}")
    if left and left["count"] > len(left.get("listed") or ()):
        said.append(more(left, "step was left not compared", "steps were left not compared"))
    return "; ".join(said) + f"; every one is in {summary.get('whole_lists', _WHOLE_LISTS)}" if said else ""


def _cross_unread_not_checked(checks: Any, not_checked: list[dict[str, Any]]) -> None:
    """The `not_checked` entry of each cross-rank kind `_cross_unread_check` made `unavailable`, so the run reads
    `degraded` as for a rank's own column not read."""
    if not isinstance(checks, Mapping):
        return
    for column, kind in CROSS_RANK_COLUMNS.items():
        check = checks.get(kind)
        if isinstance(check, Mapping) and check.get("check") == COLUMNS_NOT_READ_CHECK and "not_read_ranks" in check:
            withheld = _withheld_words(check["not_raised"]) if isinstance(check.get("not_raised"), Mapping) else ""
            # The one place the view says, in words, what the judge saw and did not raise: once an output.
            not_checked.append({"check": COLUMNS_NOT_READ_CHECK, "column": column, "kinds": [kind],
                                "ranks": list(check["not_read_ranks"]),
                                "reason": f"{check.get('reason')}; {withheld}" if withheld else check.get("reason")})


class _RowsUnread(_ColumnsUnread):
    """The `_ColumnsUnread` a `RankJudge` feeds every row of every attempt, in the order written."""

    __slots__ = ()


# The `not_checked` entries that leave the kinds they name `checked`: some of a kind's judgments
# were not made and every other was. `clip_groups` (WAVE_AE_CONTRACT.md, section 1) names
# `update_spike`, whose pairs that needed no split were judged; `token_entropy` names
# `routing_entropy_collapse`, whose routers read were judged (`routers_read`).
_PARTIAL_CHECKS = frozenset({"clip_groups", ENTROPY_CHECK})


def _partial_check(item: Mapping[str, Any]) -> bool:
    """Whether a `not_checked` entry leaves the kinds it names `checked` (`_PARTIAL_CHECKS`): some
    of their judgments were made. A `clip_groups` entry whose `compared` is 0 says none was, and
    makes `update_spike` `unavailable` (WAVE_AE_CONTRACT.md, section 1, the author's second word);
    one without the key, written before it, reads as before it."""
    if item.get("check") not in _PARTIAL_CHECKS:
        return False
    if item.get("check") == ENTROPY_CHECK:
        # Some router's share was judged: the kind stays `checked`, the others are named. None, or an entry
        # without the count: `unavailable`.
        read = item.get("routers_read")
        return type(read) is int and read > 0
    compared = item.get("compared")
    return not (type(compared) is int and compared == 0)
_STATUS_NEEDS = "the server's progress status (watchdog.json)"
_NO_STATUS = "no progress status (the server's watchdog.json): whether the job is still making progress is not checked"
_SERVER_STOPPED = ("the server has stopped (its status's summary is server_stopped) before every rank finished: a stall"
                   " or a silent rank after it stopped is not seen")


def _stopped_before_the_end(status: Mapping[str, Any]) -> bool:
    """Whether a server's status says its server stopped while a rank of the run had not finished: its
    summary is `server_stopped` (which a stop writes over `finished` too, for a run the server still held),
    and a rank's entry is not `finished`, or a rank is missing, or no rank is listed."""
    if status.get("summary") != "server_stopped":
        return False
    ranks = status.get("ranks")
    ended = (isinstance(ranks, list) and bool(ranks)
             and all(isinstance(entry, Mapping) and entry.get("state") == "finished" for entry in ranks))
    return not ended or bool(status.get("missing_ranks"))


def input_counts(records: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """How many of these records carry each input the server's kinds are judged from
    (`INPUT_NEEDS`). Give the records that count (`load_records` without `all_attempts`).

    "Carries" means the field holds something a rule reads: an empty `layers` or
    `grad_norms` does not count, an empty `weights_unchanged` does (a weight check that
    found every parameter changed), and a probe that failed carries no attention. A `layers`
    whose only entries are not objects carries no layer (`layer_entries`, row S5).
    Gradient spike coverage counts the total series selected by `_gradient_key`.
    """
    records = list(records)
    counts = _InputCounts(_gradient_key(records)).feed(records).result()
    counts["token_entropy"] = _RoutingEntropy(_router_sizes(records), _entropy_refusals(records)).feed(records).judged
    return counts


class _InputCounts:
    """`input_counts`'s state: the counts so far, fed the records that count in step order (lane 1
    of the one-engine work: `RankJudge` keeps one)."""

    __slots__ = ("counts", "grad_key")

    def __init__(self, grad_key: str) -> None:
        self.counts = dict.fromkeys(INPUT_NEEDS, 0)
        self.grad_key = grad_key

    def result(self) -> dict[str, int]:
        return dict(self.counts)

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_InputCounts":
        counts = self.counts
        for record in records:
            counts["steps"] += 1
            moe = record.get("moe")
            if isinstance(moe, Mapping) and any(
                    (total := _router_total(value)) is not None and total > 0 for value in moe.values()):
                counts["moe"] += 1
            # A total the column carries (`_carried`), as Rust counts it: a `grad_norm` of true is none (BUG-09).
            has_raw_norm = _carried(record.get("grad_norm"))
            has_clip_norm = _carried(record.get("clip_grad_norm"))
            total = has_raw_norm or has_clip_norm
            # A record holds a layer only through an entry that is an object (section 1.5; row S5, the
            # owner's approved change, Nov 24): a value that is not an object, or one whose only entries
            # are not objects, holds none, as Rust reads it.
            norms, layers = bool(_object(record, "grad_norms")), bool(layer_entries(record))
            counts["grad_total"] += has_clip_norm if self.grad_key == "clip_grad_norm" else has_raw_norm
            # A step the loss scaler skipped is no update history (RUST-12): the update rule skips it.
            # A map with no entry its column holds is an absent key (WAVE_AJ_CONTRACT.md section 2;
            # AQ5-D1, the author: "Python brought to Rust"), as `_weight_check` reads `weight_norms`.
            counts["update"] += total and _held_update_sizes(record) and not record.get("step_skipped")
            counts["weight_check"] += _unchanged_names(record) is not None and norms
            # A skip only the caller reported is not the loss scale's to judge unless the scaler was seen
            # to apply that update (`_LossScale`).
            counts["loss_scale"] += record.get("step_skipped") is not None and (
                skipped_by(record) != "caller" or record.get("scaler_applied") is True)
            counts["lr"] += _lr_values(record) is not None
            data = record.get("data")
            counts["data"] += isinstance(data, Mapping)
            # What the epoch-order and resume rules compare: a drawn batch's hash (an IterableDataset without ids= has none).
            counts["data_hash"] += isinstance(data, Mapping) and _batch_hash(data) is not None and (
                _data_int(data.get("batches")) or 0) > 0
            counts["data_loss_mask"] += has_loss_mask_stats(data)
            # `resume_incomplete` judges a resume from a checkpoint manifest or from the loss scale
            # (E3): either is its input.
            counts["checkpoint"] += isinstance(record.get("checkpoint"), Mapping) or _finite(record.get("grad_scale")) is not None
            counts["layers"] += layers
            probe = record.get("probe")
            counts["attention"] += (
                isinstance(probe, dict) and "error" not in probe
                and isinstance(probe.get("attention"), dict) and bool(probe["attention"])
            )
            counts["numbers"] += layers or total or norms
            counts["replica_spread"] += bool(_held_spread_table(record))
            system = record.get("system")
            for part in ("cuda", "nvml"):
                counts[part] += isinstance(system, dict) and isinstance(system.get(part), dict)
            wait, took = _finite_number(record.get("data_wait")), _finite_number(record.get("step_time"))
            counts["data_wait"] += wait is not None and took is not None and took > 0 and wait >= 0
            # `token_entropy` is not counted here: a record carries it only where the rule judged a router's share on
            # it (`_RoutingEntropy.judged`), which needs the run's router sizes (`input_counts`, `RankJudge`).
        return self

def _finite_number(value: Any) -> float | None:
    return _finite(value)


def _kinds_not_checked(not_checked: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """Each kind a `not_checked` entry names, with the first entry that names it."""
    named: dict[str, Mapping[str, Any]] = {}
    for item in not_checked:
        if not isinstance(item, Mapping) or _partial_check(item):
            continue
        kinds = item.get("kinds")
        if not isinstance(kinds, (list, tuple)):
            kinds = _CHECK_KINDS.get(str(item.get("check")), ())
        for kind in kinds:
            named.setdefault(str(kind), item)
    return named


def _unavailable(entry: Mapping[str, Any], **extra: Any) -> dict[str, Any]:
    return {"value": "unavailable", **extra, "check": entry.get("check"), "reason": entry.get("reason")}


def records_needed(starve_window: int = STARVE_WINDOW, update_window: int = UPDATE_WINDOW) -> dict[str, int]:
    """`RECORDS_NEEDED` as a run applies it: `starved_experts` needs the window the run was
    judged with (the `starve_window` option) and `update_spike` the baseline it was judged with
    (the `update_window` option, and two records more); every other kind its constant."""
    return {**RECORDS_NEEDED, "starved_experts": int(starve_window), "update_spike": int(update_window) + 2}


# What a kind's clean check does not show, said in its `kind_checks` entry as `note` when the
# kind is `checked`.
KIND_NOTES: dict[str, str] = {
    "replica_drift": (
        "equal replicas do not rule out silent data corruption: a corrupted gradient is reduced with the others"
        " and the same wrong result goes back to every rank, so the replicas stay equal (SCOUT, arXiv 2608.11034,"
        " pp. 1 and 3)"
    ),
}


def _noted(kind: str, value: Any) -> dict[str, str]:
    return {"note": KIND_NOTES[kind]} if kind in KIND_NOTES and value == "checked" else {}


def kind_checks(
    counts: Mapping[str, int], not_checked: Iterable[Mapping[str, Any]], *, starve_window: int = STARVE_WINDOW,
    update_window: int = UPDATE_WINDOW,
) -> dict[str, dict[str, Any]]:
    """The value of each of the server's kinds (`KIND_INPUTS`), from how many records carried
    its input (`input_counts`) and the checks that could not be made.

    A kind a `not_checked` entry names is `unavailable`, with that entry's `check` and
    `reason`, however many records carried its input: a probe that failed once leaves a
    step unjudged, as one failed memory reading does. Otherwise it is `checked` when any
    record carried the input and `not_configured` when none did.

    Every entry also has `records`, `records_needed` (`RECORDS_NEEDED`, with the
    `starve_window` and the `update_window` the run was judged with) and `enough_history`,
    which is `records >= records_needed` whatever the value. A kind is `checked` from its first
    record, so it is `enough_history` that says whether "nothing found" is a verdict yet. A
    checked kind whose clean check leaves something open says so under `note` (`KIND_NOTES`).
    `tensorquill-server` gives the same object in its report (`kind_checks`).

    A `moe_routing` entry (routers recorded with no tokens, WAVE_AF_CONTRACT.md, section 8) makes
    the MoE kinds `unavailable` only when no router of the records was read (`counts["moe"]` is 0).
    While some router was, the kinds are judged on it as before, and the entry names the others.
    """
    if counts.get("moe", 0) > 0:
        not_checked = [item for item in not_checked
                       if not (isinstance(item, Mapping) and item.get("check") == MOE_ROUTING_CHECK)]
    named = _kinds_not_checked(not_checked)
    needed = records_needed(starve_window, update_window)
    checks: dict[str, dict[str, Any]] = {}
    for kind, counter in KIND_INPUTS.items():
        records = int(counts.get(counter, 0))
        history = {"records": records, "records_needed": needed[kind], "enough_history": records >= needed[kind],
                   "needs": INPUT_NEEDS[counter]}
        if kind in named:
            checks[kind] = _unavailable(named[kind], **history)
        else:
            value = "checked" if records > 0 else "not_configured"
            checks[kind] = {"value": value, **history, **_noted(kind, value)}
    return checks


# Said as `note` on a kind's entry that would read `not_configured` beside an incident of that
# kind (`checked_where_reported`): where the incident came from.
REPORTED_NOTES: dict[str, str] = {
    "resume_incomplete": (
        "reported from the loss scale (grad_scale), which this kind's records count leaves out: it counts"
        " checkpoint records only"
    ),
}
REPORTED_NOTE = "reported from input this entry's records count leaves out"


def checked_where_reported(
    checks: Mapping[str, Any], incidents: Iterable[Mapping[str, Any]]
) -> dict[str, Any]:
    """`checks` (a `kind_checks` object) with every one of the server's kinds (`SERVER_KINDS`)
    among `incidents` that it calls `not_configured` made `checked`, with a `note` on where the
    incident came from (`REPORTED_NOTES`): a kind judged from a rank's records that reported an
    incident was checked. `resume_incomplete` is judged from a checkpoint record and also from
    the loss scale alone, and its count is of checkpoint records only, so a resume that reset
    the loss scale was reported beside "never configured" (E3, Nov 19, 2026; both detectors).
    `records` and `enough_history` stay as counted (`enough_history` is `records >=
    records_needed`), the same in both detectors; counting the loss scale for the kind needs
    `KIND_INPUTS` changed in both, which is left open. The kinds that are not read from a rank's
    records (`other_kind_checks`) are left as they are: a rank's evidence calls the cross-rank
    `duplicate_batches` `not_configured` even when the server's status lists it."""
    reported = {i.get("kind") for i in incidents if isinstance(i, Mapping)}
    out = dict(checks)
    for kind in reported:
        check = out.get(kind)
        if kind in SERVER_KINDS and isinstance(check, Mapping) and check.get("value") == "not_configured":
            out[kind] = {**check, "value": "checked", "note": REPORTED_NOTES.get(str(kind), REPORTED_NOTE)}
    return out


def other_kind_checks(
    *,
    status: Mapping[str, Any] | None,
    status_expected: bool,
    not_checked: Iterable[Mapping[str, Any]],
    flight_recorder: bool,
    traincheck: bool,
) -> dict[str, dict[str, Any]]:
    """The value of each kind that is not read from one rank's step records.

    - `job_stalled` and `rank_silent` come from the server's progress status: `checked`
      when one was read; `unavailable` (`check` `status`) when it says its server stopped before
      every rank finished (`_stopped_before_the_end`), since nothing judged the run's progress after
      that, and the incidents read from such a status list no stall (until Dec 2, 2026 they read
      `checked`); `unavailable` when one was expected (`status_expected`:
      the run is in a server's store, or a status was named) and there is none; `not_configured` for a
      local file no server was watching. Also `unavailable` when the status read names a rank
      whose liveness the server cannot judge (`_liveness_not_checked`, WAVE_AS_CONTRACT.md 5.4),
      with `check` `liveness` and the ranks' reasons, joined with "; ", as `reason`.
    - `collective_hang`, `collective_desync` and `traincheck_violation` come from files:
      `checked` when the file was given (`flight_recorder`, `traincheck`) and read,
      `unavailable` when it could not be read, `not_configured` when it was not given.
    - `duplicate_batches`, `memory_imbalance` and `replica_activation_mismatch` compare ranks,
      which one rank's evidence cannot: `not_configured` here. The all-ranks view (`--rank all`)
      judges them. `replica_activation_mismatch` reads its input from `extra_json` (`COLUMN_KINDS`),
      so a `not_checked` entry that names it (that column not read) makes it `unavailable`.

    None of these is counted in records, so they have no `records` or `records_needed`.
    Their source is whole once it is read (the status is the server's own verdict, which
    waits out its silence thresholds there; a file holds a finished analysis), so
    `enough_history` is true exactly when the kind is `checked`.
    """
    named = _kinds_not_checked(not_checked)
    checks: dict[str, dict[str, Any]] = {}
    unjudged, why = _liveness_not_checked(status)
    for kind in ("job_stalled", "rank_silent"):
        if status is not None and unjudged:
            checks[kind] = _unavailable({"check": "liveness", "reason": "; ".join(why)}, needs=_STATUS_NEEDS)
        elif status is not None and _stopped_before_the_end(status):
            checks[kind] = _unavailable({"check": "status", "reason": _SERVER_STOPPED}, needs=_STATUS_NEEDS)
        elif status is not None:
            checks[kind] = {"value": "checked", "needs": _STATUS_NEEDS}
        elif status_expected:
            checks[kind] = _unavailable({"check": "status", "reason": _NO_STATUS}, needs=_STATUS_NEEDS)
        else:
            checks[kind] = {"value": "not_configured", "needs": _STATUS_NEEDS}
    for given, needs, kinds in (
        (flight_recorder, "PyTorch Flight Recorder dumps (flight_recorder=)", ("collective_hang", "collective_desync")),
        (traincheck, "TrainCheck results (traincheck=)", ("traincheck_violation",)),
    ):
        for kind in kinds:
            if kind in named:
                checks[kind] = _unavailable(named[kind], needs=needs)
            else:
                checks[kind] = {"value": "checked" if given else "not_configured", "needs": needs}
    for kind in ("duplicate_batches", "memory_imbalance", "replica_activation_mismatch"):
        checks[kind] = {"value": "not_configured", "needs": "every rank's report (--rank all)"}
    if "replica_activation_mismatch" in named:
        checks["replica_activation_mismatch"] = _unavailable(named["replica_activation_mismatch"],
                                                             needs="every rank's report (--rank all)")
    for kind, check in checks.items():
        # After `value`, before `needs`, where the server's kinds have it.
        checks[kind] = {"value": check["value"], "enough_history": check["value"] == "checked",
                        **{key: value for key, value in check.items() if key != "value"}}
    return checks


def kind_history(check: Any) -> str | None:
    """What a `kind_checks` entry says about a checked kind's history: `enough`,
    `not_enough` (its rule is still warming up: "nothing found" is not a verdict yet), or
    `not_stated` for an entry without `enough_history`, which a version before the field
    wrote and which is never read as enough. None for a kind that is not `checked`."""
    if not isinstance(check, Mapping) or check.get("value") != "checked":
        return None
    enough = check.get("enough_history")
    return "not_stated" if not isinstance(enough, bool) else "enough" if enough else "not_enough"


def checked_counts(evidence: Mapping[str, Any]) -> dict[str, Any] | None:
    """How many kinds have each value in an evidence file's `kind_checks`, with the names of
    the unavailable ones: `{"kinds", "checked", "not_configured", "unavailable", "unavailable_kinds"}`.
    Of the checked kinds, `not_enough_history` counts those whose rule is still warming up,
    named under `not_enough_history_kinds`, and `history_not_stated` those whose entry does
    not say (a file from before `enough_history`). None for evidence without the key.
    `kinds` is every kind this version knows (35)."""
    checks = evidence.get("kind_checks")
    if not isinstance(checks, Mapping):
        return None
    of = {value: [kind for kind in INCIDENT_CLASSES if isinstance(checks.get(kind), Mapping)
                  and checks[kind].get("value") == value] for value in KIND_CHECK_VALUES}
    history = {kind: kind_history(checks[kind]) for kind in of["checked"]}
    warming = [kind for kind, found in history.items() if found == "not_enough"]
    return {"kinds": len(INCIDENT_CLASSES), **{value: len(kinds) for value, kinds in of.items()},
            "unavailable_kinds": of["unavailable"], "not_enough_history": len(warming),
            "not_enough_history_kinds": warming,
            "history_not_stated": sum(found == "not_stated" for found in history.values())}


def kinds_by_value(evidence: Mapping[str, Any]) -> dict[str, Any] | None:
    """An evidence file's `kind_checks` by value, for a reader who wants names and not every
    entry. None for evidence without the key.

    - `checked`: the kinds whose rule ran with enough history. "Nothing found" is a verdict
      for these only.
    - `not_enough_history`: the kinds that are checked and still warming up, each with its
      `records` and `records_needed`. Their slowest rule could not have fired yet. One that
      is among the incidents all the same, found by a rule of the kind that needs fewer
      records, has `"reported": true`: the incident stands.
    - `not_configured`, and `unavailable` with each kind's reason.
    - `history_not_stated`, only when there are any: checked kinds of a file written before
      `enough_history`. They are not listed as checked, because the file does not say.
    """
    checks = evidence.get("kind_checks")
    if not isinstance(checks, Mapping):
        return None
    listed = [(kind, check) for kind, check in checks.items() if isinstance(check, Mapping)]
    history = {kind: kind_history(check) for kind, check in listed}
    not_stated = [kind for kind, _ in listed if history[kind] == "not_stated"]
    reported = _reported_kinds(evidence)
    return {
        "checked": [kind for kind, _ in listed if history[kind] == "enough"],
        "not_enough_history": {
            kind: {**{key: check[key] for key in ("records", "records_needed") if key in check},
                   **({"reported": True} if kind in reported else {})}
            for kind, check in listed if history[kind] == "not_enough"
        },
        "not_configured": [kind for kind, check in listed if check.get("value") == "not_configured"],
        "unavailable": {kind: check.get("reason") for kind, check in listed if check.get("value") == "unavailable"},
        **({"history_not_stated": not_stated} if not_stated else {}),
    }


def _reported_kinds(evidence: Mapping[str, Any]) -> set[Any]:
    incidents = evidence.get("incidents")
    return {i.get("kind") for i in incidents if isinstance(i, Mapping)} if isinstance(incidents, (list, tuple)) else set()


def checked_line(evidence: Mapping[str, Any]) -> str | None:
    """`3 of 36 kinds checked, 1 of them without enough history yet (grad_spike 3 of 13
    records), 33 not configured`, and `, N unavailable (...)` when any is, for the summary; None for
    evidence that does not say what was checked. The part about history is there only when a
    checked kind is still warming up, or when the file does not say. A warming-up kind that
    is among the incidents is marked "but reported by a faster rule", so the line is not read
    against the incident."""
    counts = checked_counts(evidence)
    if counts is None:
        return None
    line = f"{counts['checked']} of {counts['kinds']} kinds checked"
    if counts["not_enough_history"]:
        checks, reported = evidence["kind_checks"], _reported_kinds(evidence)
        each: list[str] = []
        unit = False  # " records" after the first count only
        for kind in counts["not_enough_history_kinds"]:
            seen, needed = checks[kind].get("records"), checks[kind].get("records_needed")
            starting = checks[kind].get("starting_state")
            if isinstance(starting, list) and starting and all(isinstance(r, Mapping) for r in starting):
                # A router still in the state it started in (rules contract, part 3): the kind's
                # records may be past its need, so their count would not say why it is short.
                said = f"{kind}: " + ", ".join(
                    f"router {r.get('router')} flagged since step 0 on {r.get('samples')} of {MOE_START_GRACE} samples"
                    for r in starting)
            else:
                said = f"{kind} {seen} of {needed}" if seen is not None and needed is not None else kind
                if not unit and " of " in said:
                    said, unit = said + " records", True
            each.append(said + (" but reported by a faster rule" if kind in reported else ""))
        line += f", {counts['not_enough_history']} of them without enough history yet ({', '.join(each)})"
    if counts["history_not_stated"]:
        line += f", {counts['history_not_stated']} of them with no word on their history (an older version wrote this)"
    line += f", {counts['not_configured']} not configured"
    if counts["unavailable"]:
        line += f", {counts['unavailable']} unavailable ({', '.join(counts['unavailable_kinds'])})"
    return line


# The kinds a rank whose liveness cannot be judged leaves unchecked, in the order the server's
# `liveness_not_checked` reason names them (`run_state` in watchdog.rs).
LIVENESS_KINDS = ("rank_silent", "job_stalled")


def _liveness_not_checked(status: Mapping[str, Any] | None) -> tuple[list[int], list[str]]:
    """The ranks of a server's status whose liveness it cannot judge, and why: a rank of a records
    folder with no beat file, or every rank of a folder on a network filesystem (WAVE_AS_CONTRACT.md
    section 5.4, Q10 (a), the owner's), whose entry has `liveness: "not_checked"` and
    `liveness_reason`. A rank the folder says ended has no `liveness` key, and a status from before
    the key has none, so neither gives any. The server's rule (`run_state` in watchdog.rs, lane FR-4),
    kept here: the ranks in the status's order, each a whole number that fits 32 bits, with no sorting
    and no merging of repeats; the reasons distinct, in the order first met, `unknown` for one that is
    not text, and taken from an entry whose rank is not such a number too."""
    ranks: list[int] = []
    why: list[str] = []
    for entry in (status.get("ranks") or ()) if isinstance(status, Mapping) else ():
        if not isinstance(entry, Mapping) or entry.get("liveness") != "not_checked":
            continue
        rank = entry.get("rank")
        if isinstance(rank, int) and not isinstance(rank, bool) and -(2 ** 31) <= rank < 2 ** 31:
            ranks.append(rank)
        said = entry.get("liveness_reason")
        said = said if isinstance(said, str) else "unknown"
        if said not in why:
            why.append(said)
    return ranks, why


def _checkpoint_tensors_by_rank(found: Mapping[int, Any]) -> list[dict[str, Any]]:
    """Each judged rank's `checkpoint_tensors` (CHECKPOINT_TENSOR_CONTRACT.md, section 4), for the
    all-ranks view's `checkpoint_tensors_by_rank`, as `skipped_updates_by_rank` carries its key:
    `{"rank", "checkpoint_tensors"}` for each rank whose evidence or report has the block, by rank,
    unchanged. Each rank loaded its own checkpoint, so the blocks are not added up."""
    return [{"rank": number, "checkpoint_tensors": dict(block)} for number, block in sorted(found.items())
            if isinstance(block, Mapping)]


def checkpoint_tensors_block(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The evidence's `checkpoint_tensors` (CHECKPOINT_TENSOR_CONTRACT.md, section 4): how many
    judged resumes' loads recorded `tensors` that is `compared` or `unavailable`, and the first
    five by step, as `resume_incomplete` lists its changes. None when there is none, so a capture
    written before the key gives the evidence it gave."""
    if not entries:
        return None
    return {"resumes": len(entries), "entries": sorted(entries, key=lambda e: e["step"])[:CHANGES_LISTED]}


# The `not_checked` entry of a watcher's evidence once its source holds a record whose identity is not valid.
UNREAD_RECORD_CHECK = "records"


def _unread_entry(error: MalformedRecordError) -> dict[str, Any]:
    """The `not_checked` entry `watch` writes when a later look meets a record whose identity is not valid: every
    kind judged from a rank's records (`KIND_INPUTS`) is `unavailable`, with the refusal's own words (the field, the
    value and the line), so the run reads degraded and never healthy over a line that could not be read."""
    return {"check": UNREAD_RECORD_CHECK, "kinds": [kind for kind in INCIDENT_CLASSES if kind in KIND_INPUTS],
            "reason": f"{error}; nothing from that record on is judged"}
