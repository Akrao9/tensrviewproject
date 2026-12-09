"""The MCP server's series tool, `get_series`: one layer's, parameter's, router's, logged scalar's, or the probe's
head's or attention module's values over a step range, thinned to at most `MAX_POINTS` points with the stride
reported, with what every recorded step in the range did (`_over_range`); and the check that a router's samples in
an evidence file are of the records read now (`_router_steps_changed`).

Divided out of `mcp_server.py` on Dec 6, 2026, moved without a change: `tensorquill.mcp_server` still gives every name
defined here.

Imports: the standard library and, of the package, `compact`, `evidence`, `sink`, `mcp_source` and `mcp_render`.
It must not import `mcp_server`, `mcp_tools` or `mcp_protocol`, which import it.
"""

from __future__ import annotations

import difflib
import math
import statistics
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from . import compact as _compact
from .sink import is_records_path
from .evidence import (
    ALL_RANKS_VIEW,
    HEAD_NUMBERS,
    _attention_values,
    _router_total,  # the detectors' rule for a router's counts on a record (wave AP, AO-05)
    routers_refused,  # the judge's rule for a router whose counts hold a negative number
    merged_scalar_points,
)
from .mcp_source import DATA_SCALARS, SERIES_KINDS, RUN_LEVEL, ToolError, Source, _judged_rank, _integer
from .mcp_render import _routing, _is_number, _strict_number, _too_large, _finite


DEFAULT_POINTS = 200
MAX_POINTS = 1000


# The probe's series (`probe=`, lane X5, CLI-14): its language-model head numbers (`probe.head`)
# and each attention module's statistics (`probe.attention`). Named in an error's list of kinds
# only where the records hold some, and never chosen over another kind for a name both hold
# unless `kind` says so: a call that read a layer before these were served reads it still.
PROBE_KINDS = ("head", "attention")
# Kinds listed in error messages only when the records hold them or the caller asked for them.
OPTIONAL_KINDS = ("data", *PROBE_KINDS)
KIND_WORDS = {"attention": "attention module", "data": "data metric"}
# The head's numbers a series shows: the five `head_logit_trends` reads and the positions counted.
HEAD_COLUMNS = (*HEAD_NUMBERS, "positions", "nonfinite_positions", "overflow_positions")


# --- Series -------------------------------------------------------------------------------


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
        # A compact file keeps samples only around its incidents, and the series copies those
        # samples' overloaded and dead experts onto the records' shares. The counts it kept have
        # to be the counts the records hold now: a later attempt under the same run id that draws
        # other shares does not keep the old alerts. A local evidence file does not name the
        # attempt it judged; a judge's report does, and that number is kept here, so the report
        # is not used for a later attempt even when the kept steps still have its counts.
        kept = {s["step"]: s for s in document.get("samples") or ()
                if isinstance(s, dict) and s.get("router") == name and isinstance(s.get("step"), int)
                and not s.get("missing") and _router_total(s.get("counts")) is not None}
        if not kept:
            return None  # no flags to attach to this series
        # A local evidence file does not name the attempt it judged. A judge's report does, and
        # that number is kept in the compact file: it is not the records' attempt when a later
        # attempt is what the records hold now.
        named_attempt = document.get("attempt")
        file_attempt = named_attempt if isinstance(named_attempt, int) and not isinstance(named_attempt, bool) else None
        at_kept: dict[int, Any] = {}
        attempts: set[Any] = set()
        for record in records:  # rank_records returns the resolved rows in step order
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
    # Optional kinds (`data`, probe kinds) are listed where the records hold them, or where they were asked for.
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
    recorded, with no share; older captures lacking `max_abs_logit` or `z_loss` omit those keys."""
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


def _rows(kind: str, name: str, records: Iterable[Mapping[str, Any]], expert: int | None) -> list[tuple[int, dict[str, Any]]]:
    """`(step, columns)` for every record that carries the series."""
    rows: list[tuple[int, dict[str, Any]]] = []
    for record in records:
        step = int(record["step"])
        if kind == "layer":
            layers = record.get("layers")
            stats = layers.get(name) if isinstance(layers, Mapping) else None  # section 1.5: no object, no point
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


def get_series(source: Source, arguments: Mapping[str, Any], fits: Callable[[dict[str, Any]], bool] = lambda _: True) -> dict[str, Any]:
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

    held = source.rank_records(rank)
    refusals: dict[str, dict[str, Any]] = {}
    if held is not None:
        # A router whose counts held a negative number is refused from that record on, by the judge's own rule
        # (`routers_refused`), so the series and the check against an evidence file read it where the judge did.
        refusing, refusals = routers_refused(held[0])
        held = (refusing, *held[1:])
    origin: dict[str, Any]
    evidence: Mapping[str, Any] | None = None
    # Compact evidence that left samples out (`compact._omits`): with the records held, a router's
    # series is read from them and only its flags from this file's samples (CLI-06, Nov 18, 2026).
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
                    # Another rank's or run's evidence, or one that does not say whose (lane U7,
                    # Nov 19, 2026: rank 0's samples were answered as rank 1's); or this rank's, of
                    # records that changed after it was written (BUG-25, wave AO: the capture grew
                    # and the file's older samples answered). This rank is read from its own
                    # records, and judged on them where they are a capture.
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
        rows = _sample_rows(name, evidence, expert)
        if held is not None:
            # The router's token entropy is in the records, not in the samples: added at the steps both have.
            entropy = {}
            for record in records:
                moe = record.get("moe")
                counts = moe.get(name) if isinstance(moe, Mapping) else None
                found = _entropy_columns(record, name, len(counts) if isinstance(counts, list) else 0)
                if found:
                    entropy[int(record["step"])] = found
            for step, point in rows:
                point.update(entropy.get(step, {}))
    else:
        rows = _rows(kind, name, records if held is not None else (), expert)
        if kind == "scalar" and held is not None and scalar_only:
            rows = _merged_scalar_rows(name, rows, records, scalar_only)
        if window is not None and kind == "router":
            # The flags are the detectors' as this file has them: a rebuild from the records could
            # use other thresholds or detectors than the ones that wrote it.
            kept = dict(_sample_rows(name, window, None))
            for step, point in rows:
                if step in kept:
                    point.update(overloaded=kept[step]["overloaded"], dead=kept[step]["dead"])
            compact_note = (
                "The routing at every recorded step is read from the step records. overloaded, dead and"
                " first_flagged_step are the detectors' flags from the evidence file's own samples, so they cover only"
                " the steps it keeps, and first_flagged_step is the first flagged among those. The file is"
                f" {_compact.describe(window)}."
            )
    if not rows:
        refused = _router_refused(name, refusals, evidence) if kind == "router" else None
        raise ToolError(f"no step carries values for the {_word(kind)} {name!r} yet."
                        + _not_read(kind, name, records if held is not None else ())
                        + (f" It is refused from step {refused['step']}: {refused['reason']}." if refused else ""))
    columns = list(dict.fromkeys(column for _, point in rows for column in point))
    if expert is not None and all(point.get("expert_share") is None for _, point in rows):
        raise ToolError(f"the router {name!r} has no expert {expert}: its experts are numbered from 1.")
    if stat is not None:
        if stat not in columns:
            raise ToolError(f"the {_word(kind)} {name!r} has no `{stat}`. It has: {', '.join(columns)}.")
        columns = [stat]
    else:  # asked for by name only: the token count is the same at every step of most runs
        columns = [column for column in columns if column != "routed_tokens"]
    first, last = rows[0][0], rows[-1][0]
    inside = [row for row in rows if (start is None or row[0] >= start) and (end is None or row[0] <= end)]
    if not inside:
        raise ToolError(
            f"the {_word(kind)} {name!r} has no recorded step between {start if start is not None else first} and"
            f" {end if end is not None else last}: it is recorded at {len(rows)} steps, from {first} to {last}."
            + (f" {compact_note}" if compact_note is not None and held is None else "")
        )
    stride = math.ceil(len(inside) / max_points)
    while True:
        shown = inside[::stride]
        answer: dict[str, Any] = {
            "name": name, "kind": kind, **origin,
            "recorded": {"first_step": first, "last_step": last, "steps": len(rows)},
            "range": {"start": inside[0][0], "end": inside[-1][0], "steps": len(inside)},
            "stride": stride, "points": len(shown), "steps": [step for step, _ in shown],
            "values": {column: [_strict_number(point.get(column)) for _, point in shown] for column in columns},
            "over_range": {column: _over_range(inside, column) for column in columns if column != "largest_expert"},
        }
        if kind == "router":
            answer["experts_are_numbered_from"] = 1
            if (refused := _router_refused(name, refusals, evidence)) is not None:
                answer["refused"] = refused  # why the series ends where it does
            # How the routing reached the capture (part 7): said once, on the first record that knows.
            said = next((r["moe_source"] for r in (records if held is not None else ())
                         if isinstance(r.get("moe_source"), Mapping) and name in r["moe_source"]),
                        (evidence or {}).get("moe_source"))
            answer.update(_routing(said, [name]))
            flagged = [step for step, point in inside if point.get("overloaded") or point.get("dead")]
            if flagged:
                answer["first_flagged_step"] = flagged[0]
        if compact_note is not None:
            answer["compact"] = compact_note
        if other_note is not None:
            answer["evidence_file"] = other_note
        if also:
            answer["also"] = (f"{name!r} is also the name of {' and of '.join(map(_a, also))} of the probe: pass "
                              + " or ".join(f"kind={k!r}" for k in also) + " for that series")
        if stride > 1:
            answer["note"] = (
                f"every {stride}th recorded step is shown; over_range covers every recorded step in the range, so a"
                " one-step spike is in max and max_step even when its point is not shown. Narrow start and end to see each step."
            )
        if fits(answer) or len(shown) <= 1:
            return answer
        stride *= 2
