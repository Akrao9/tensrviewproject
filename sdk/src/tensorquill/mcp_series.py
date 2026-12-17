"""The MCP server's series tool, `get_series`: one layer's, parameter's, router's, logged scalar's, or the probe's
head's or attention module's values over a step range, thinned to at most `MAX_POINTS` points with the stride
reported, with what every recorded step in the range did (`_over_range`); and the check that a router's samples in
an evidence file are of the records read now (`_router_steps_changed`).

Divided out of `mcp_server.py` on Dec 6, 2026, moved without a change: `tensorquill.mcp_server` still gives every name
defined here. Since Dec 11, 2026 a series read once is kept in the index the source keeps with the rank's records
(`mcp_source.SeriesIndex`, `_kept_series`), and a window of it is found by halving: the last ten points of a loss at
50,000 records took 122 ms on the first query and 0.04 ms on the next (Apple M1 Pro, Python 3.12.3).

Imports: the standard library and, of the package, `compact`, `evidence_whole`, `evidence_common`, `evidence_trends`,
`evidence_activations`, `evidence_moe`, `evidence_records`, `sink`, `mcp_source` and `mcp_render`. It must not import
`mcp_server`, `mcp_tools` or `mcp_protocol`, which import it.
"""

from __future__ import annotations

import bisect
import difflib
import math
import statistics
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from . import compact as _compact
from . import evidence_whole as _ev_whole
from .sink import is_records_path
from .evidence_common import ALL_RANKS_VIEW, _router_total
from .evidence_trends import HEAD_NUMBERS
from .evidence_activations import _attention_values
from .evidence_moe import routers_refused
from .evidence_records import merged_scalar_points
from .mcp_source import (
    DATA_SCALARS, SERIES_KEPT, SERIES_KINDS, RUN_LEVEL, SeriesIndex, ToolError, Source, _judged_rank, _integer,
)
from .mcp_render import _routing, _is_number, _strict_number, _too_large, _finite


DEFAULT_POINTS = 200
MAX_POINTS = 1000


PROBE_KINDS = ("head", "attention")
OPTIONAL_KINDS = ("data", *PROBE_KINDS)
KIND_WORDS = {"attention": "attention module", "data": "data metric"}
HEAD_COLUMNS = (*HEAD_NUMBERS, "positions", "nonfinite_positions", "overflow_positions")



def _same_rank_and_run(document: Mapping[str, Any], rank: int, records: list[dict[str, Any]]) -> bool:
    """Whether an evidence file judged exactly these records' rank and run, so its samples and
    flags can stand for them. A file that does not say its rank is not taken on trust."""
    runs = {record.get("run_id") if isinstance(record.get("run_id"), str) else "" for record in records}
    own_run = document.get("run_id") if isinstance(document.get("run_id"), str) else ""
    return _judged_rank(document) == rank and len(runs) <= 1 and own_run in (runs or {own_run})


def _steps_said(steps: list[int]) -> str:
    if not steps:
        return "no step"
    return f"step {steps[0]}" if len(steps) == 1 else f"{len(steps)} steps, steps {steps[0]} to {steps[-1]}"


def _router_steps_changed(name: str, document: Mapping[str, Any], records: list[dict[str, Any]]) -> str | None:
    """None when one rank's evidence file judged the router `name` at exactly the steps, with
    exactly the counts, that `records` hold for it now; else what differs, for the answer. The
    records may have changed after the file was written: a capture that grew, or one started again
    (BUG-25, wave AO). Steps on which neither has a point (no counts, no routed token) are left out
    on both sides, as a series leaves them out."""
    if _compact._omits(document) is not None:
        kept = {s["step"]: s for s in document.get("samples") or ()
                if isinstance(s, dict) and s.get("router") == name and isinstance(s.get("step"), int)
                and not s.get("missing") and _router_total(s.get("counts")) is not None}
        if not kept:
            return None
        named_attempt = document.get("attempt")
        file_attempt = named_attempt if isinstance(named_attempt, int) and not isinstance(named_attempt, bool) else None
        at_kept: dict[int, Any] = {}
        attempts: set[Any] = set()
        for record in records:
            step = int(record["step"])
            if step not in kept:
                continue
            attempts.add(record.get("attempt", 0))
            moe = record.get("moe")
            counts = moe.get(name) if isinstance(moe, Mapping) else None
            if _router_total(counts) is not None:
                at_kept[step] = list(counts)
        flagged = [step for step, sample in kept.items() if sample.get("overloaded") or sample.get("dead")]
        named = min(flagged) if flagged else min(kept)
        if file_attempt is not None and attempts and file_attempt not in attempts:
            return (
                f"the router {name!r} at step {named} of attempt {file_attempt}, not attempt "
                f"{min(attempts)} of the records read here"
            )
        for step in sorted(kept):
            if step not in at_kept:
                return f"the router {name!r} at step {step}, which the current records do not hold"
            if list(kept[step].get("counts") or []) != at_kept[step]:
                return f"the router {name!r} with different counts at step {step}"
        return None

    judged: dict[int, Any] = {}
    for sample in document.get("samples") or ():
        if (isinstance(sample, dict) and sample.get("router") == name and not sample.get("missing")
                and _router_point(sample.get("counts"), None, None) is not None):
            judged[int(sample["step"])] = sample.get("counts")
    held: dict[int, Any] = {}
    for record in records:
        moe = record.get("moe")
        counts = moe.get(name) if isinstance(moe, Mapping) else None
        if _record_router_point(counts, None, None) is not None:
            held[int(record["step"])] = counts
    if judged == held:
        return None
    at = sorted(judged)
    now = sorted(held)
    differ = next((step for step in at if step in held and held[step] != judged[step]), None)
    return (
        f"the router {name!r} at {_steps_said(at)}, and the records read here hold it at {_steps_said(now)}"
        + (f", with other counts at step {differ}" if differ is not None and at == now else "")
        + "; the records differ from what it judged, as when a capture grew or was started again"
    )


def _sample_names(evidence: Mapping[str, Any]) -> dict[str, dict[str, None]]:
    found: dict[str, dict[str, None]] = {kind: {} for kind in SERIES_KINDS}
    for sample in evidence.get("samples") or ():
        if isinstance(sample, dict) and isinstance(sample.get("router"), str):
            found["router"].setdefault(sample["router"])
    return found


def _word(kind: str) -> str:
    return KIND_WORDS.get(kind, kind)


def _a(kind: str) -> str:
    word = _word(kind)
    return f"{'an' if word[0] in 'aeiou' else 'a'} {word}"


def _resolve(name: str, kind: str | None, names: Mapping[str, Mapping[str, None]], what: str) -> str:
    """The kind of series `name` is, or a `ToolError` that says what the names here are. Without
    `kind`, a name a probe kind shares with one other kind is that other kind (`PROBE_KINDS`)."""
    holders = [k for k in SERIES_KINDS if name in names[k]]
    if kind is not None and kind in holders:
        return kind
    if kind is None and len([k for k in holders if k not in PROBE_KINDS]) == 1:
        return next(k for k in holders if k not in PROBE_KINDS)
    if kind is None and len(holders) == 1:
        return holders[0]
    if kind is None and holders:
        raise ToolError(f"{name!r} is the name of {' and of '.join(map(_a, holders))} here: pass kind= to choose.")
    if holders:
        raise ToolError(f"{name!r} is {_a(holders[0])} here, not {_a(kind)}: pass kind={holders[0]!r}, or leave kind out.")
    shown = [k for k in SERIES_KINDS if k not in OPTIONAL_KINDS or names[k] or k == kind]
    pool = {n: k for k in ([kind] if kind else shown) for n in names[k]}
    close = difflib.get_close_matches(name, list(pool), n=5, cutoff=0.5)
    counts = ", ".join(f"{len(names[k])} {_word(k)}{'s' if len(names[k]) != 1 else ''}" for k in shown)
    kinds = ", ".join(map(_word, shown[:-1])) + f" or {_word(shown[-1])}"
    text = f"no {_word(kind) if kind else kinds} is named {name!r} in {what}, which has {counts}."
    if close:
        text += " Closest names: " + ", ".join(f"{n} ({pool[n]})" for n in close) + "."
    else:
        first = [f"{n} ({k})" for k in ([kind] if kind else shown) for n in list(names[k])[:4]]
        text += (" Names here start: " + ", ".join(first) + ".") if first else ""
    raise ToolError(text + " Names are the ones an incident's `where` gives; a router is named, not numbered.")


def _columns(value: Any) -> dict[str, Any]:
    """One recorded value as named columns: a number is `value`, a list one column an entry."""
    if isinstance(value, Mapping):
        return {str(k): v for k, v in value.items() if not isinstance(v, (Mapping, list))}
    if isinstance(value, list):
        return {f"group{i}": v for i, v in enumerate(value) if not isinstance(v, (Mapping, list))}
    return {"value": value}


def _router_refused(name: str, refusals: Mapping[str, Mapping[str, Any]],
                    evidence: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Why a router's series ends where it does, when the router was refused: `{"router", "step", "reason"}`, the
    reason as `not_checked`'s `router` entry words it. From the records read here (`routers_refused`, a negative
    count), else from the evidence's `not_checked` `router` entry (a router the capture refused, or one the judge
    refused for a negative count), whose reason names each router in turn; None for a router not refused."""
    if name in refusals:
        return {"router": name, "step": refusals[name]["step"], "reason": refusals[name]["reason"]}
    for item in (evidence or {}).get("not_checked") or ():
        if not isinstance(item, Mapping) or item.get("check") != "router" or name not in (item.get("routers") or ()):
            continue
        reason = str(item.get("reason") or "")
        own = next((part if part.startswith("router ") else "router " + part for part in reason.split("; router ")
                    if part.startswith((f"router {name} ", f"{name} "))), reason)
        steps = item.get("steps")
        step = steps.get(name, item.get("step")) if isinstance(steps, Mapping) else item.get("step")
        return {"router": name, "step": step, "reason": own}
    return None


def _record_router_point(counts: Any, diversity: Any, expert: int | None) -> dict[str, Any] | None:
    """A router's point from a step record's counts, or None where the record holds none. The one
    rule for that is the detectors' (`evidence._router_total`): a list of signed 64-bit integers, no
    bool among them, whose sum is above 0; on any other the evidence has a missing sample. Every
    reader of a record's counts here goes through it, so a series read from the records and the
    check of whether they are still what an evidence file judged (`_router_steps_changed`) hold a
    point at the steps the evidence does (wave AP, AO-05: `sum` raised on text, and a bool made a
    point the file never judged). A sample's counts, which the detectors wrote, go to
    `_router_point` as before."""
    tokens = _router_total(counts)
    if tokens is None or tokens <= 0:
        return None
    return _router_point(counts, diversity, expert)


def _router_point(counts: Any, diversity: Any, expert: int | None) -> dict[str, Any] | None:
    if not isinstance(counts, list) or not counts:
        return None
    tokens = sum(counts)
    if tokens <= 0:
        return None
    largest = max(range(len(counts)), key=lambda i: counts[i])
    point = {
        "diversity": diversity, "largest_share": counts[largest] / tokens, "largest_expert": largest + 1,
        "experts_with_no_tokens": sum(1 for c in counts if c == 0), "routed_tokens": tokens,
    }
    if expert is not None:
        point["expert_share"] = counts[expert - 1] / tokens if expert <= len(counts) else None
    return point


def _entropy_columns(record: Mapping[str, Any], name: str, experts: int) -> dict[str, Any]:
    """A router's token entropy and logit statistics on a record (`init(token_entropy=True)`), where it carries one:
    `token_entropy` (mean over the step's tokens in nats), `token_entropy_share` (that over ln(n_experts), 1.0 is
    uniform, which `routing_entropy_collapse` judges), and where recorded, `max_abs_logit` (largest `|logit|`
    ignoring `-inf` masks) and `z_loss` (mean squared logsumexp). A mean that is not a finite number is shown as
    recorded, with no share; older captures lacking `max_abs_logit` or `z_loss` omit those keys, and so does a
    sigmoid-scored router's entry (`Router(..., scoring="sigmoid")`), which has no `z_loss`: the answer names its
    scoring (`_entropy_scoring`)."""
    entropy = record.get("token_entropy")
    entry = entropy.get(name) if isinstance(entropy, Mapping) else None
    if not isinstance(entry, Mapping) or "mean" not in entry:
        return {}
    mean = entry["mean"]
    finite = isinstance(mean, (int, float)) and not isinstance(mean, bool) and math.isfinite(mean)
    out: dict[str, Any] = {
        "token_entropy": mean,
        **({"token_entropy_share": mean / math.log(experts)} if finite and experts >= 2 else {}),
    }
    for field in ("max_abs_logit", "z_loss"):
        if field in entry:
            out[field] = entry[field]
    return out


def _entropy_scoring(records: Iterable[Mapping[str, Any]], name: str) -> str | None:
    """"sigmoid" when a record's `token_entropy` entry for the router says its mean is over its normalised sigmoid
    scores (`"scoring": "sigmoid"`); None otherwise, a softmax's entry having no such key."""
    for record in records:
        entropy = record.get("token_entropy")
        entry = entropy.get(name) if isinstance(entropy, Mapping) else None
        if isinstance(entry, Mapping) and isinstance(entry.get("scoring"), str):
            return entry["scoring"]
    return None


def _rows(kind: str, name: str, records: Iterable[Mapping[str, Any]], expert: int | None) -> list[tuple[int, dict[str, Any]]]:
    """`(step, columns)` for every record that carries the series."""
    rows: list[tuple[int, dict[str, Any]]] = []
    for record in records:
        step = int(record["step"])
        if kind == "layer":
            layers = record.get("layers")
            stats = layers.get(name) if isinstance(layers, Mapping) else None
            point = _columns(stats) if isinstance(stats, Mapping) else None
        elif kind == "parameter":
            point = {
                column: (record.get(field) or {})[name]
                for field, column in (("grad_norms", "grad_norm"), ("weight_norms", "weight_norm"), ("update_rms", "update_rms"))
                if isinstance(record.get(field), Mapping) and name in record[field]
            } or None
        elif kind == "router":
            moe_stats = record.get("moe_stats")
            stats = moe_stats.get(name) if isinstance(moe_stats, Mapping) else None
            diversity = stats.get("diversity") if isinstance(stats, Mapping) else None
            moe = record.get("moe")
            counts = moe.get(name) if isinstance(moe, Mapping) else None
            point = _record_router_point(counts, diversity, expert)
            if point is not None:
                point.update(_entropy_columns(record, name, len(counts)))
        elif kind == "data":
            data = record.get("data")
            value = data.get(name) if isinstance(data, Mapping) and name in DATA_SCALARS else None
            point = _columns(value) if value is not None else None
        elif kind in PROBE_KINDS:
            point = _probe_point(kind, name, record.get("probe"))
        else:
            logged = record.get("scalars")
            if isinstance(logged, Mapping) and name in logged:
                value = logged[name]
            elif name in RUN_LEVEL:
                value = record.get(name)
            else:
                value = None
            point = _columns(value) if value is not None else None
        if point:
            rows.append((step, point))
    return rows


def _merged_scalar_rows(name: str, rows: list[tuple[int, dict[str, Any]]], records: Iterable[Mapping[str, Any]],
                        scalar_only: Iterable[Mapping[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    """A logged scalar's rows with the scalar-only records' points merged in by step
    (WAVE_AL_CONTRACT.md section 4.6, Q6 a: at a step one of them has, its point is the one row,
    the highest `seq`'s), in step order. A scalar that no scalar-only record names keeps its rows."""
    standing = merged_scalar_points((), scalar_only).get(name)
    if not standing:
        return rows
    kept = [(step, point) for step, point in rows if step not in standing]
    return sorted([*kept, *((step, _columns(value)) for step, value in standing.items())], key=lambda row: row[0])


def _probe_point(kind: str, name: str, probe: Any) -> dict[str, Any] | None:
    """One probe's point of the head or of an attention module, or None where the probe failed,
    did not read the head, or did not see the module. The head gives its numbers
    (`HEAD_COLUMNS`); an attention module what the detectors judge (`_attention_values`): the
    mean of its heads' finite entropy shares, its largest finite logit and how many heads had a
    share, with the rows counted. Never the per-head lists or the attention map, which are not
    one value a step, nor the head's text fields (its module, dtypes)."""
    if not isinstance(probe, Mapping) or "error" in probe:
        return None
    if kind == "head":
        head = probe.get("head")
        if not isinstance(head, Mapping) or head.get("module") != name or "not_read" in head:
            return None
        return {column: head[column] for column in HEAD_COLUMNS
                if column in head and (head[column] is None or _is_number(head[column]))} or None
    attention = probe.get("attention")
    stats = attention.get(name) if isinstance(attention, Mapping) else None
    if not isinstance(stats, Mapping):
        return None
    share, logit, heads = _attention_values(stats)
    point: dict[str, Any] = {"entropy_share": share, "max_logit": logit, "heads": heads}
    for column in ("masked_rows", "invalid_rows", "rows"):
        if _is_number(stats.get(column)):
            point[column] = stats[column]
    return point


def _not_read(kind: str, name: str, records: Iterable[Mapping[str, Any]]) -> str:
    """Why the probe's head has no point: the first probe's reason, when one gave one."""
    if kind != "head":
        return ""
    for record in records:
        probe = record.get("probe")
        head = probe.get("head") if isinstance(probe, Mapping) else None
        if isinstance(head, Mapping) and head.get("module") == name and "not_read" in head:
            return f" The probe did not read it: {head['not_read']} (step {record.get('step')})."
    return ""


def _sample_rows(name: str, evidence: Mapping[str, Any], expert: int | None) -> list[tuple[int, dict[str, Any]]]:
    """A router's series from the detectors' per-step samples, which also say how many experts
    each sample has flagged overloaded and dead."""
    rows: list[tuple[int, dict[str, Any]]] = []
    for sample in evidence.get("samples") or ():
        if not isinstance(sample, dict) or sample.get("router") != name or sample.get("missing"):
            continue
        if sample.get("counts") is not None and _router_total(sample["counts"]) is None:
            raise ToolError(f"the evidence file's sample of the router {name!r} at step {sample.get('step')} holds counts"
                            " that are not whole numbers, so the file gives no series of it.")
        point = _router_point(sample.get("counts"), sample.get("diversity"), expert)
        if point is not None:
            point["overloaded"] = len(sample.get("overloaded") or ())
            point["dead"] = len(sample.get("dead") or ())
            rows.append((int(sample["step"]), point))
    return sorted(rows, key=lambda row: row[0])


class _Series:
    """One series' rows in step order, with what the whole series says: its steps, for finding a window by
    halving when they ascend (None when they do not, and a window is then found by reading every row), its
    columns in the order they first appear, and, for a series of one expert, whether no point holds its share. `basis` is what the
    rows were read from besides the rank's records (an evidence file's samples, a compact file), compared by
    identity: a kept series stands only while that object is the one read now."""

    __slots__ = ("basis", "rows", "steps", "columns", "no_expert_share")

    def __init__(self, rows: list[tuple[int, dict[str, Any]]], basis: tuple[Any, ...], expert: int | None) -> None:
        self.basis = basis
        self.rows = rows
        steps = [step for step, _ in rows]
        self.steps = steps if all(a <= b for a, b in zip(steps, steps[1:])) else None
        self.columns = list(dict.fromkeys(column for _, point in rows for column in point))
        self.no_expert_share = expert is not None and all(point.get("expert_share") is None for _, point in rows)

    def window(self, start: int | None, end: int | None) -> list[tuple[int, dict[str, Any]]]:
        if self.steps is None:
            return [row for row in self.rows if (start is None or row[0] >= start) and (end is None or row[0] <= end)]
        low = 0 if start is None else bisect.bisect_left(self.steps, start)
        high = len(self.steps) if end is None else bisect.bisect_right(self.steps, end)
        return self.rows[low:high]


def _index_of(source: Any, held: Any) -> SeriesIndex | None:
    """The series index the source keeps with the records it gave, or None (a source that keeps none, or records
    it did not give)."""
    finder = getattr(source, "series_index", None)
    return finder(held[0]) if held is not None and callable(finder) else None


def _kept_series(index: SeriesIndex | None, key: tuple[Any, ...], basis: tuple[Any, ...],
                 make: Callable[[], list[tuple[int, dict[str, Any]]]], expert: int | None) -> _Series:
    """The series `key` from the index when it was built on this same `basis`, else built by `make` and kept,
    the least recently asked of more than `SERIES_KEPT` dropped. A kept series' points are never written to."""
    if index is None:
        return _Series(make(), basis, expert)
    held = index.series.get(key)
    if held is not None and len(held.basis) == len(basis) and all(a is b for a, b in zip(held.basis, basis)):
        index.series.move_to_end(key)
        return held
    made = _Series(make(), basis, expert)
    index.series[key] = made
    index.series.move_to_end(key)
    while len(index.series) > SERIES_KEPT:
        index.series.popitem(last=False)
    return made


def _over_range(rows: list[tuple[int, dict[str, Any]]], column: str) -> dict[str, Any]:
    """What a column did over every recorded step in the range, sampled or not. An integer too
    large for a float is counted apart (`too_large_for_a_float`), out of min, max and median: it
    is finite, and no float holds it."""
    held = [(step, point[column]) for step, point in rows if point.get(column) is not None]
    finite = [(step, number) for step, value in held if (number := _finite(value)) is not None]
    out: dict[str, Any] = {"recorded": len(held)}
    if finite:
        low, high = min(finite, key=lambda item: item[1]), max(finite, key=lambda item: item[1])
        out.update({
            "min": _strict_number(low[1]), "min_step": low[0], "max": _strict_number(high[1]), "max_step": high[0],
            "median": _strict_number(statistics.median(number for _, number in finite)),
            "first": _strict_number(finite[0][1]), "last": _strict_number(finite[-1][1]),
        })
    large = [step for step, value in held if _too_large(value)]
    bad = [step for step, value in held if _finite(value) is None and not _too_large(value)]
    if bad:
        out.update({"not_finite": len(bad), "first_not_finite_step": bad[0]})
    if large:
        out.update({"too_large_for_a_float": len(large), "first_too_large_step": large[0]})
    return out


WHOLE_COLUMNS = ("grad_norm", "weight_norm")


def _whole_series(source: Source, name: str, kind: str | None, stat: str | None, start: int | None, end: int | None,
                  max_points: int, fits: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    """A sharded parameter's whole values (or, for `grad_norm`, the whole model's total) per step, combined from the
    stored records of every rank of a run folder, or the records of the run a folder of records files every rank
    writes to holds (`evidence_whole.whole_norms`), by `evidence_whole.whole_series`: per replica group its ranks, the
    steps, the whole values and each rank's slice's value; the steps of the range at which a value was not made,
    each with its ranks and why (`not_checked`); the parameter's reason when it is sharded and never combined. Read
    on each call, with no index kept; thinned to `max_points` steps as any series is."""
    if kind not in (None, "parameter"):
        raise ToolError("`whole` is for a parameter, or for the total grad_norm: drop `kind` or pass kind='parameter'.")
    if stat is not None and stat not in WHOLE_COLUMNS:
        raise ToolError(f"`stat` with `whole` must be one of {', '.join(WHOLE_COLUMNS)}, not {stat!r}.")
    shape, folder, _ = source.locate()
    if shape != "store":
        raise ToolError("whole values are combined from every rank's records of a run folder in a tensorquill-server"
                        " store, or of a folder of records files every rank writes to: start the server on the run"
                        " folder (runs/<run_id>) or on that folder to read them.")
    found = _ev_whole.whole_norms(folder)
    total = name == "grad_norm"
    columns = ("grad_norm",) if total else tuple(c for c in WHOLE_COLUMNS if stat in (None, c))
    groups: dict[tuple[int, ...], dict[str, Any]] = {}
    not_checked: list[dict[str, Any]] = []
    for entry in found["steps"]:
        step = entry["step"]
        if (start is not None and step < start) or (end is not None and step > end):
            continue
        for item in entry["not_checked"]:
            if total or not item.get("parameters") or name in item["parameters"] or item.get("parameters_omitted"):
                not_checked.append(item)
        for group in entry["groups"]:
            held = group if total else group["params"].get(name)
            point = {c: held[c] for c in columns if isinstance(held, Mapping) and isinstance(held.get(c), Mapping)}
            if point:
                groups.setdefault(tuple(group["ranks"]), {"rows": []})["rows"].append((step, point))
    if not groups and not not_checked and name not in found["not_combined"]:
        raise ToolError(f"no rank of this run labels {name!r} as a slice of a sharded parameter, so it has no whole"
                        " values: ask without `whole` for its own values." if not total else
                        "no rank of this run labels a slice, so there is no whole total: ask without `whole`.")
    stride = 1
    while True:
        answer: dict[str, Any] = {
            "name": name, "whole": True, "stride": stride,
            "groups": [{"ranks": list(ranks), "steps": [s for s, _ in rows["rows"][::stride]],
                        "values": {c: [_strict_number((p.get(c) or {}).get("whole")) for _, p in rows["rows"][::stride]]
                                   for c in columns},
                        "by_rank": _by_rank(rows["rows"][::stride], columns[0])}
                       for ranks, rows in sorted(groups.items())],
            "not_checked": not_checked[:_ev_whole.PARAMETERS_LISTED * 8],
            **({"not_checked_omitted": len(not_checked) - _ev_whole.PARAMETERS_LISTED * 8}
               if len(not_checked) > _ev_whole.PARAMETERS_LISTED * 8 else {}),
            **({"not_combined": found["not_combined"][name]} if name in found["not_combined"] else {}),
            "words": f"each rank's own value is {_ev_whole.SLICE_WORDS}; the whole is the root of the sum of the"
                     " squares of one replica group's slices, never summed over replicas",
        }
        longest = max((len(g["steps"]) for g in answer["groups"]), default=0)
        if (longest <= max_points and fits(answer)) or longest <= 1:
            return answer
        stride *= 2


def _by_rank(rows: list[tuple[int, Mapping[str, Any]]], column: str) -> dict[str, list[Any]]:
    ranks = sorted({rank for _, point in rows for rank in ((point.get(column) or {}).get("by_rank") or {})}, key=int)
    return {rank: [_strict_number(((point.get(column) or {}).get("by_rank") or {}).get(rank)) for _, point in rows]
            for rank in ranks}


def get_series(source: Source, arguments: Mapping[str, Any], fits: Callable[[dict[str, Any]], bool] = lambda _: True) -> dict[str, Any]:
    """One series over a step range, as the tool answers it. A reply that `fits` refuses is shown again with
    twice the stride until it fits or holds one point; what does not depend on the stride (the range's summary
    of each column, the router's refusal, routing, scoring and first flagged step) is computed once before that,
    so only the steps and values shown are built again. Before Dec 11, 2026 a reply cut from 128 points to 8
    computed the whole range's summary, median included, five times. The judge's refusal of a router with a
    negative count (`routers_refused`) runs only for a series that can be a router's (the kind asked is a router,
    or none is asked and a router has the name), and then over every record of the rank, so a refusal before the
    range is still said; at 50,000 records it took 19 ms of a logged loss's series."""
    name = arguments.get("name")
    if not isinstance(name, str) or not name:
        raise ToolError("`name` is required: a layer (module), parameter, router, logged scalar, or the probe's head or"
                        " attention module, as an incident's `where` names it.")
    kind = arguments.get("kind")
    kind = "layer" if kind == "module" else kind
    if kind is not None and kind not in SERIES_KINDS:
        raise ToolError(f"`kind` must be one of {', '.join(SERIES_KINDS)}, not {kind!r}.")
    stat = arguments.get("stat")
    if stat is not None and not isinstance(stat, str):
        raise ToolError("`stat` must be a string, such as abs_max or grad_norm.")
    rank = _integer(arguments, "rank", minimum=0)
    expert = _integer(arguments, "expert", minimum=1)
    start, end = _integer(arguments, "start"), _integer(arguments, "end")
    if start is not None and end is not None and start > end:
        raise ToolError(f"`start` ({start}) is after `end` ({end}).")
    max_points = _integer(arguments, "max_points", minimum=1, maximum=MAX_POINTS) or DEFAULT_POINTS
    whole = arguments.get("whole", False)
    if not isinstance(whole, bool):
        raise ToolError("`whole` must be true or false.")
    if whole:
        return _whole_series(source, name, kind, stat, start, end, max_points, fits)

    held = source.rank_records(rank)
    index = _index_of(source, held)
    refusals: dict[str, dict[str, Any]] = {}
    if held is not None and (kind or "router") == "router" and name in held[1]["router"]:
        refused_here = index.refused if index is not None else None
        if refused_here is None:
            refused_here = routers_refused(held[0])
            if index is not None:
                index.refused = refused_here
        refusing, refusals = refused_here
        held = (refusing, *held[1:])
    origin: dict[str, Any]
    evidence: Mapping[str, Any] | None = None
    window: Mapping[str, Any] | None = None
    compact_note: str | None = None
    other_note: str | None = None
    if held is None:
        opened = source.open(rank)
        if opened["shape"] != "rank":
            raise ToolError(
                "this all-ranks evidence file has no step records, and its run folder is not on this machine:"
                " start the server on the run folder (runs/<run_id>), or with --records, to read series."
            )
        evidence, names, origin = opened["evidence"], _sample_names(opened["evidence"]), {"records": None}
        omits = _compact._omits(evidence) is not None
        what = (
            f"the {'compact ' if omits else ''}evidence file {source.path}, which has only its routers' samples"
            f"{' of the steps it keeps' if omits else ''} (start the server on the .jsonl capture or the run folder,"
            " or with --records, for layers and parameters)"
        )
        if omits:
            sampled = evidence["compact"].get("sampled_steps") or [None, None]
            compact_note = (
                "This series is read from this file's samples alone, so its steps, recorded and over_range cover only"
                f" the steps it keeps, not the run, whose samples run from step {sampled[0]} to {sampled[-1]}. The"
                f" file is {_compact.describe(evidence)}. For every step, start the server on the .jsonl capture or"
                " the run folder, or with --records."
            )
    else:
        records, names, origin, scalar_only = held
        what = f"rank {origin['rank']}'s step records"
        if (kind or "router") == "router" and name in names["router"]:
            path_kind, path, _ = source.locate()
            if path_kind == "capture":
                evidence = source.capture_evidence(path, origin["rank"])
            elif path_kind == "evidence" and source.document(path).get("view") != ALL_RANKS_VIEW:
                document = source.document(path)
                same = _same_rank_and_run(document, origin["rank"], records)
                omits = same and _compact._omits(document) is not None
                changed = _router_steps_changed(name, document, records) if same else None
                if same and changed is None:
                    evidence = document
                    if omits:
                        window, evidence = evidence, None
                else:
                    held_in = Path(origin["records"])
                    if held_in.is_file() and is_records_path(held_in):
                        evidence = source.capture_evidence(held_in, origin["rank"])
                    judged = _judged_rank(document)
                    other_note = (
                        f"The evidence file {source.path} judged "
                        + (changed if changed is not None else
                           (f"rank {judged}" if judged is not None else "a rank it does not name")
                           + (f" of run {document.get('run_id')!r}" if document.get("run_id") else "")
                           + f", not rank {origin['rank']}'s records read here")
                        + ", so its samples and flags are not used:"
                        + (" this series and its flags are from the detectors run on those records."
                           if evidence is not None else " this series is from those records, with no flags.")
                    )
    asked = kind
    kind = _resolve(name, kind, names, what)
    also = [k for k in PROBE_KINDS if k != kind and name in names[k]] if asked is None else []
    if expert is not None and kind != "router":
        raise ToolError(f"`expert` is for a router's series; {name!r} is {_a(kind)}.")
    if evidence is not None and any(isinstance(s, dict) and s.get("router") == name for s in evidence.get("samples") or ()):
        judged = evidence

        def from_samples() -> list[tuple[int, dict[str, Any]]]:
            made = _sample_rows(name, judged, expert)
            if held is not None:
                entropy = {}
                for record in records:
                    moe = record.get("moe")
                    counts = moe.get(name) if isinstance(moe, Mapping) else None
                    found = _entropy_columns(record, name, len(counts) if isinstance(counts, list) else 0)
                    if found:
                        entropy[int(record["step"])] = found
                for step, point in made:
                    point.update(entropy.get(step, {}))
            return made

        series = _kept_series(index, (kind, name, expert, "samples"), (judged.get("samples"),), from_samples, expert)
    else:
        def from_records() -> list[tuple[int, dict[str, Any]]]:
            made = _rows(kind, name, records if held is not None else (), expert)
            if kind == "scalar" and held is not None and scalar_only:
                made = _merged_scalar_rows(name, made, records, scalar_only)
            return made

        series = _kept_series(index, (kind, name, expert, "records"), (), from_records, expert)
        if window is not None and kind == "router":
            plain, flags = series, window

            def flagged() -> list[tuple[int, dict[str, Any]]]:
                kept = dict(_sample_rows(name, flags, None))
                return [(step, {**point, "overloaded": kept[step]["overloaded"], "dead": kept[step]["dead"]})
                        if step in kept else (step, point) for step, point in plain.rows]

            series = _kept_series(index, (kind, name, expert, "window"), (flags,), flagged, expert)
            compact_note = (
                "The routing at every recorded step is read from the step records. overloaded, dead and"
                " first_flagged_step are the detectors' flags from the evidence file's own samples, so they cover only"
                " the steps it keeps, and first_flagged_step is the first flagged among those. The file is"
                f" {_compact.describe(window)}."
            )
    rows = series.rows
    if not rows:
        refused = _router_refused(name, refusals, evidence) if kind == "router" else None
        raise ToolError(f"no step carries values for the {_word(kind)} {name!r} yet."
                        + _not_read(kind, name, records if held is not None else ())
                        + (f" It is refused from step {refused['step']}: {refused['reason']}." if refused else ""))
    columns = list(series.columns)
    if expert is not None and series.no_expert_share:
        raise ToolError(f"the router {name!r} has no expert {expert}: its experts are numbered from 1.")
    if stat is not None:
        if stat not in columns:
            raise ToolError(f"the {_word(kind)} {name!r} has no `{stat}`. It has: {', '.join(columns)}.")
        columns = [stat]
    else:
        columns = [column for column in columns if column != "routed_tokens"]
    first, last = rows[0][0], rows[-1][0]
    inside = series.window(start, end)
    if not inside:
        raise ToolError(
            f"the {_word(kind)} {name!r} has no recorded step between {start if start is not None else first} and"
            f" {end if end is not None else last}: it is recorded at {len(rows)} steps, from {first} to {last}."
            + (f" {compact_note}" if compact_note is not None and held is None else "")
        )
    stride = math.ceil(len(inside) / max_points)
    head: dict[str, Any] = {
        "name": name, "kind": kind, **origin,
        "recorded": {"first_step": first, "last_step": last, "steps": len(rows)},
        "range": {"start": inside[0][0], "end": inside[-1][0], "steps": len(inside)},
    }
    over_range = {column: _over_range(inside, column) for column in columns if column != "largest_expert"}
    tail: dict[str, Any] = {}
    if kind == "router":
        tail["experts_are_numbered_from"] = 1
        if (refused := _router_refused(name, refusals, evidence)) is not None:
            tail["refused"] = refused
        facts = index.routers.get(name) if index is not None else None
        if facts is None:
            facts = (next((r["moe_source"] for r in (records if held is not None else ())
                           if isinstance(r.get("moe_source"), Mapping) and name in r["moe_source"]), None),
                     _entropy_scoring(records if held is not None else (), name))
            if index is not None:
                index.routers[name] = facts
        said, scoring = facts
        tail.update(_routing(said if said is not None else (evidence or {}).get("moe_source"), [name]))
        if scoring is not None:
            tail["token_entropy_scoring"] = scoring
        flagged = [step for step, point in inside if point.get("overloaded") or point.get("dead")]
        if flagged:
            tail["first_flagged_step"] = flagged[0]
    if compact_note is not None:
        tail["compact"] = compact_note
    if other_note is not None:
        tail["evidence_file"] = other_note
    if also:
        tail["also"] = (f"{name!r} is also the name of {' and of '.join(map(_a, also))} of the probe: pass "
                        + " or ".join(f"kind={k!r}" for k in also) + " for that series")
    while True:
        shown = inside[::stride]
        answer: dict[str, Any] = {
            **head, "stride": stride, "points": len(shown), "steps": [step for step, _ in shown],
            "values": {column: [_strict_number(point.get(column)) for _, point in shown] for column in columns},
            "over_range": over_range, **tail,
        }
        if stride > 1:
            answer["note"] = (
                f"every {stride}th recorded step is shown; over_range covers every recorded step in the range, so a"
                " one-step spike is in max and max_step even when its point is not shown. Narrow start and end to see each step."
            )
        if fits(answer) or len(shown) <= 1:
            return answer
        stride *= 2
