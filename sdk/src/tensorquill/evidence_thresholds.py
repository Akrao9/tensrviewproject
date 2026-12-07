"""The detector options (`THRESHOLD_NAMES`, `THRESHOLD_DEFAULTS`): checked when given
(`check_thresholds`), read back from evidence or a report (`applied_thresholds`), compared across ranks, said in a
line (`thresholds_line`), and whether they moved between looks (`_thresholds_moved`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`,
`evidence_weights`. It must not import `evidence`, nor a module after it in the order `evidence.py`'s docstring
gives.
"""

from __future__ import annotations

import json
import math
from typing import Any, Mapping

from .evidence_common import (
    ALL_RANKS_VIEW, DRIFT_TOLERANCE, OVERLOAD_THRESHOLD, STARVE_RATIO, STARVE_WINDOW, UPDATE_WINDOW, _rank_ranges,
)
from .evidence_weights import BELOW_PRECISION_INCIDENT, BELOW_PRECISION_SHOWN, BELOW_PRECISION_VALUES


# The detector options: `build_evidence`'s, and the keys of the judge's `--thresholds`. The five numbers, and
# `below_precision` (whether a stall of a weight held as a 16-bit float is an incident, "incident", or shown
# beside the kind's check, "shown"), which is read and compared with them so a report made with one value is not
# read as the other.
THRESHOLD_NAMES = ("overload_threshold", "drift_tolerance", "starve_window", "starve_ratio", "update_window",
                   "below_precision")
THRESHOLD_DEFAULTS: dict[str, Any] = {
    "overload_threshold": OVERLOAD_THRESHOLD, "drift_tolerance": DRIFT_TOLERANCE,
    "starve_window": STARVE_WINDOW, "starve_ratio": STARVE_RATIO,
    "update_window": UPDATE_WINDOW, "below_precision": BELOW_PRECISION_SHOWN,
}
# What a report that does not list `below_precision` was made with: before the option every stall was an incident.
BELOW_PRECISION_UNLISTED = BELOW_PRECISION_INCIDENT


def _threshold_problem(name: str, value: Any) -> str | None:
    """Why the detectors refuse `value` for the option `name`, or None. The rule and its words
    were the Rust detectors' (`Thresholds::parse`) until they were retired: the three shares and
    tolerances finite and at least 0 (a whole number is one), the two windows whole and at
    least 1. A bool is none of these (JSON's `true` is not a number)."""
    if name in ("overload_threshold", "drift_tolerance", "starve_ratio"):
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if not number or not math.isfinite(value) or value < 0:
            return f"{name} must be a finite number of at least 0, got {value!r}"
    elif name in ("starve_window", "update_window"):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            return f"{name} must be at least 1 and a whole number, got {value!r}"
    elif name == "below_precision" and (not isinstance(value, str) or value not in BELOW_PRECISION_VALUES):
        return f"below_precision must be one of {', '.join(BELOW_PRECISION_VALUES)}, got {value!r}"
    return None


def check_thresholds(*, none_given: bool = False, **given: Any) -> None:
    """Raise `ValueError` for a detector option the detectors refuse (`_threshold_problem`)
    (E6 / DET-15, Nov 19, 2026: the Python detectors took a negative
    tolerance or `starve_window=0` and judged with it). `given` is any of the
    `THRESHOLD_NAMES`; one left out is not checked, nor one that is None, which
    `watch` and the command line read as "not given". `none_given=True` checks None too, for
    `build_evidence`, whose options have no "not given"."""
    for name in THRESHOLD_NAMES:
        if name not in given or (given[name] is None and not none_given):
            continue
        problem = _threshold_problem(name, given[name])
        if problem is not None:
            raise ValueError(f"the detectors refuse these thresholds: {problem}")


def _given_thresholds(options: Mapping[str, Any]) -> dict[str, Any]:
    """The thresholds a caller gave: those that are in `options` and not None. None is "not given"."""
    return {name: options[name] for name in THRESHOLD_NAMES if options.get(name) is not None}


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _read_thresholds(report: Mapping[str, Any] | None) -> tuple[dict[str, Any], list[str]]:
    """`applied_thresholds`, and the names of the six that the report does not list in a form
    read here, each of which is given as this version's default (`thresholds_assumed`)."""
    listed = (report or {}).get("thresholds")
    listed = listed if isinstance(listed, Mapping) else {}
    out = dict(THRESHOLD_DEFAULTS)
    read: set[str] = set()
    for name in ("overload_threshold", "drift_tolerance", "starve_ratio"):
        value = listed.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
            out[name] = value
            read.add(name)
    for name in ("starve_window", "update_window"):
        if _count(listed.get(name)):
            out[name] = listed[name]
            read.add(name)
    if listed.get("below_precision") in BELOW_PRECISION_VALUES:
        out["below_precision"] = listed["below_precision"]
        read.add("below_precision")
    else:
        # A report from before the option (or with a value this version does not read) judged every stall as an
        # incident: it is read as made with "incident", never as the default "shown" it was not made with.
        out["below_precision"] = BELOW_PRECISION_UNLISTED
    return out, [name for name in THRESHOLD_NAMES if name not in read]


def applied_thresholds(report: Mapping[str, Any] | None) -> dict[str, Any]:
    """The six thresholds a server's report says it applied (its `thresholds`), in the shape
    `build_evidence` takes them. One the report does not list reads as the default. Which ones were read
    so is `thresholds_assumed`."""
    return _read_thresholds(report)[0]


def thresholds_assumed(report: Mapping[str, Any] | None) -> list[str]:
    """The names of the thresholds that a server's report does not list in a form this
    version reads (not there, as from a server older than the threshold, or of another type),
    and that `applied_thresholds` therefore gives as this version's defaults, which that server
    may not have applied; `below_precision` is given as "incident" (`BELOW_PRECISION_UNLISTED`),
    what every judge before the option applied. Empty for a report of this version's judge, which
    lists them all."""
    return _read_thresholds(report)[1]


def _judged_thresholds(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """The six thresholds one rank's evidence was judged with: those it lists as applied
    (`detection.thresholds`, a server's or this process's), else `build_evidence`'s `thresholds`,
    which it lists only when one is not the default, else the six defaults."""
    detection = evidence.get("detection")
    if isinstance(detection, Mapping) and isinstance(detection.get("thresholds"), Mapping):
        return {**THRESHOLD_DEFAULTS, **detection["thresholds"]}
    if isinstance(evidence.get("thresholds"), Mapping):
        return {**THRESHOLD_DEFAULTS, **evidence["thresholds"]}
    return dict(THRESHOLD_DEFAULTS)


def _thresholds_by_rank(sets: Mapping[int, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Each set of thresholds the ranks were judged with, with its ranks, in the order of the
    first rank judged with it: the all-ranks view's `thresholds_by_rank` entries."""
    judged_by: dict[str, dict[str, Any]] = {}
    for number, values in sets.items():
        judged_by.setdefault(json.dumps(values, sort_keys=True), {"ranks": [], "thresholds": dict(values)})["ranks"].append(number)
    return [{"ranks": found["ranks"], "rank_ranges": _rank_ranges(found["ranks"]), "thresholds": found["thresholds"]}
            for found in judged_by.values()]


def _same_threshold(asked: Any, applied: Any) -> bool:
    """Whether a report applied the value asked for. A float that went to the server as JSON
    text may come back one unit in the last place apart, which is the same threshold."""
    numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (asked, applied))
    if numbers and (isinstance(asked, float) or isinstance(applied, float)):
        return math.isclose(asked, applied, rel_tol=1e-12, abs_tol=0.0)
    return _same_value(asked, applied)


def _same_value(one: Any, other: Any) -> bool:
    """Equality where true and false are not the numbers 1 and 0."""
    if isinstance(one, bool) or isinstance(other, bool):
        return type(one) is type(other) and one == other
    return bool(one == other)


def _threshold_text(value: Any) -> str:
    return repr(value)


def _off_default(values: Any) -> list[str]:
    """`name value (default: D)` for each of the thresholds in `values` that is not the default."""
    values = values if isinstance(values, Mapping) else {}
    return [
        f"{name} {_threshold_text(values[name])} (default: {_threshold_text(THRESHOLD_DEFAULTS[name])})"
        for name in THRESHOLD_NAMES
        if name in values and not _same_threshold(values[name], THRESHOLD_DEFAULTS[name])
    ]


def thresholds_line(evidence: Mapping[str, Any]) -> str | None:
    """One line that names every applied threshold that is not the default, with its value and
    the default; None when all six are the defaults.

    A reader of a server's report takes the thresholds the server applied (`read_server_report`),
    so a run judged by other values than the defaults must say so wherever it is summarised.
    It reads what the evidence lists as applied: `detection.thresholds` for one rank of a
    server's store, whether the server judged or this process did, and `thresholds` in the
    all-ranks view, or every set of `thresholds_by_rank` with its ranks when the judged ranks
    differ. Evidence with no `detection` (a local `.jsonl` file, or a store's parts read without
    `--watch`) is `build_evidence`'s: it lists the six as `thresholds` only when one is not the
    default, so at the defaults it lists none and gives None, as evidence from before the key does.
    The ranks put together by `combine_rank_evidence` (`compare`'s, which has `judged_ranks` and no
    `view`) are read as the all-ranks view is, set by set: some may be judged by their server's
    report and some here (lane AD1).
    """
    if evidence.get("view") == ALL_RANKS_VIEW or ("judged_ranks" in evidence and "detection" not in evidence):
        who = "the server applied" if evidence.get("view") == ALL_RANKS_VIEW else "the ranks were judged with"
        sets = evidence.get("thresholds_by_rank")
        if isinstance(sets, list) and len(sets) > 1:
            named = []
            for found in sets:
                ranks = [r for r in found.get("ranks") or () if isinstance(r, int)]
                off = _off_default(found.get("thresholds"))
                if off:
                    named.append(f"on rank{'s' if len(ranks) != 1 else ''} {_rank_ranges(ranks, 8)}: {', '.join(off)}")
            off = ["; ".join(named)] if named else []
        else:
            off = _off_default(evidence.get("thresholds"))
    else:
        detection = evidence.get("detection")
        if isinstance(detection, Mapping):
            who = "the server applied" if detection.get("source") == "server" else "the detectors ran here with"
            off = _off_default(detection.get("thresholds"))
        else:  # a local file, or a store's parts read without --watch: judged here
            who = "the detectors ran here with"
            off = _off_default(evidence.get("thresholds"))
    if not off:
        return None
    return f"Thresholds that are not the defaults: {who} {', '.join(off)}."


def _thresholds_moved(look: Mapping[str, Any], judged: Mapping[str, Any] | None) -> bool:
    """Whether the rank's newest report, `behind` its store, lists other thresholds than the report
    `judged` that was last current: its server was started again with others, so a result judged
    under the old ones is not the run's under those in force (`thresholds_changed`, lane AD1)."""
    newest = look.get("report")
    if look.get("state") != "behind" or not isinstance(newest, Mapping) or not isinstance(judged, Mapping):
        return False
    now, then = applied_thresholds(newest), applied_thresholds(judged)
    return any(not _same_threshold(now[name], then[name]) for name in THRESHOLD_NAMES)
