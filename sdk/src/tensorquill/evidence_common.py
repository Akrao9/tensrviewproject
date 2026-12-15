"""What every part of the evidence shares: the detectors' default thresholds and their notes, the readers of a
record's fields as the wire carries them (`_wire_float`, `_carried`, `layer_entries`, `_router_counts` and
the like), the robust score beside a ratio (`robust_score`), the values logged around a step (`scalar_context`),
rank numbers in words (`_rank_ranges`) and the few names several views use (`ALL_RANKS`, `NO_PEER_WORDS`,
`UNREAD_SPREAD_STEPS_KEPT`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. It imports none of the other evidence modules. It must not import
`evidence`, nor a module after it in the order `evidence.py`'s docstring gives.
"""

from __future__ import annotations

import bisect
import math
from array import array
from typing import Any, Container, Iterable, Mapping

from .flight_rows import _encodable
from . import evidence_system as _ev_system


OVERLOAD_THRESHOLD = 0.35
DRIFT_TOLERANCE = 1e-6
STARVE_WINDOW = 50
STARVE_RATIO = 0.1
STARVE_MIN_EXPECTED = 100
DIVERSITY_DROP = 0.6
OVERLOAD_JUMP = 0.25
OVERLOAD_MIN_HISTORY = 10
OVERLOAD_WINDOW = 50
SPIKE_FACTOR = 5.0
SPIKE_WINDOW = 50
SPIKE_MIN_HISTORY = 10
SPIKE_SUSTAIN = 3
UPDATE_ALPHA = 0.05
UPDATE_WINDOW = 100
ACT_SPIKE_FACTOR = 5.0
ACT_WINDOW = 50
ACT_MIN_HISTORY = 10
ACT_DRIFT_FACTOR = 3.0
ACT_RECENT = 10
ACT_DEAD_RISE = 0.25
ACT_DRIFT_NEEDS = 2 * ACT_WINDOW + ACT_RECENT
ATTN_MIN_HISTORY = 2
ATTN_WINDOW = 5
ATTN_SUSTAIN = 2
ATTN_COLLAPSE_RATIO = 0.5
ATTN_UNIFORM = 0.98
ATTN_UNIFORM_RISE = 0.2
ATTN_LOGIT_FACTOR = 2.0
ATTN_KINDS = ("attention_collapse", "attention_uniform", "attention_logit_growth")
ATTN_MODULES = 20
STALL_STEPS = 3
STALL_ONSETS = 20
ENTROPY_COLLAPSE_RATIO = 0.5
ENTROPY_WINDOW = 50
ENTROPY_MIN_HISTORY = 10
ENTROPY_SUSTAIN = 3
ENTROPY_ROUTERS = 20
ENTROPY_GAP = 10
ENTROPY_STEPS_SHOWN = 5
SCALE_SKIP_RUN = 10
SCALE_FLOOR = 1.0


def _is_non_finite(value: Any) -> bool:
    """A recorded NaN or infinity (a float, or the sink's string). An integer too large for a float
    is not one: it is finite, and unreadable where a float is wanted, as the Rust detectors read it
    (`detect/extra_json.rs`), so it raises nothing and is no `non_finite` value (wave AO, BUG-25)."""
    if isinstance(value, str):
        return value in ("nan", "inf", "-inf")
    if isinstance(value, float):
        return not math.isfinite(value)
    return False


_INT64 = (-(2**63), 2**63 - 1)
_WIRE_NON_FINITE = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}
_UNCARRIED = object()


def layer_entries(record: Mapping[str, Any]) -> list[tuple[Any, Mapping[str, Any]]]:
    """The layers a record holds, `(name, stats)` in stored order: the entries of its `layers`
    that are objects (WAVE_AL_CONTRACT.md section 1.5). An entry that is not an object (`5`, a
    null struct in protocol 5's column) and a `layers` value that is not an object (`[1, 2]`,
    `null`) are absent to every detector, as Rust reads them, and are never raised on."""
    layers = record.get("layers")
    if not isinstance(layers, Mapping):
        return []
    return [(name, stats) for name, stats in layers.items() if isinstance(stats, Mapping)]


def _recorded_diversity(stats: Any) -> float | None:
    """A router's recorded `diversity` when it is a finite number, else None, so the rule takes it
    from the counts (WAVE_AL_CONTRACT.md section 1.5): as Rust's `Number` reads it, a bool, a
    string (the sink's `"nan"` among them), `null`, a list, an object and a value that is not
    finite are absent, and so is the whole entry when it is not an object."""
    value = stats.get("diversity") if isinstance(stats, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _router_counts(value: Any) -> list[int] | None:
    """A router's counts as the `moe_counts` column carries them, a list of signed 64-bit integers
    (a bool is not one), else None: that router is then absent from the record, as Rust sees it."""
    if not isinstance(value, list):
        return None
    low, high = _INT64
    if all(isinstance(c, int) and not isinstance(c, bool) and low <= c <= high for c in value):
        return value
    return None


def _router_total(value: Any) -> int | None:
    """The sum of a router's counts when the column carries them (`_router_counts`), else None, in one
    pass over the counts (lane AF-W: the read rule reads a read router's counts once)."""
    if not isinstance(value, list):
        return None
    low, high = _INT64
    total = 0
    for c in value:
        if not isinstance(c, int) or isinstance(c, bool) or not low <= c <= high:
            return None
        total += c
    return total


def _wire_float(value: Any) -> Any:
    """One value as a `float64` column carries it (`flight.py`'s `_float`): a number, None for a
    null, a non-finite float for the sink's "nan", "inf" and "-inf"; `_UNCARRIED` for anything else,
    a bool, other text and an integer too large for a float among them."""
    if value is None:
        return None
    if isinstance(value, bool):
        return _UNCARRIED
    if isinstance(value, (int, float)):
        try:
            return float(value)
        except OverflowError:
            return _UNCARRIED
    if isinstance(value, str) and value in _WIRE_NON_FINITE:
        return _WIRE_NON_FINITE[value]
    return _UNCARRIED


def _carried(value: Any) -> bool:
    """Whether a `float64` column carries `value` (`_wire_float`): a number, or the sink's "nan",
    "inf" or "-inf". A null is no value, and so is anything the column cannot carry (a bool, other
    text), which Rust never sees (its column is null): such a field is absent to every rule."""
    found = _wire_float(value)
    return found is not None and found is not _UNCARRIED


def _gradient_key(records: Iterable[Mapping[str, Any]]) -> str:
    """The run's total gradient norm series: the pre-clipping `clip_grad_norm` once any record holds
    one the column carries (`_carried`), else `grad_norm`, as Rust switches (`Gradients::row`,
    `measure.rs`). A record with `clip_grad_norm` that holds no value does not say the run clips: an
    explicit null switched the whole run off `grad_norm` here and not in Rust (BUG-09)."""
    return "clip_grad_norm" if any(_carried(r.get("clip_grad_norm")) for r in records) else "grad_norm"


def _spread_values(value: Any) -> list[float] | None:
    """One parameter's gathered spread as the `replica_spread` column carries it (WAVE_AJ_CONTRACT.md,
    section 1), a list of floats, a null read as NaN as Rust reads it; else None, and the entry is
    absent. A value that is not finite stays one (`non_finite`); a value that is not a number leaves
    the entry out. `[]` is held and says nothing: it is judged as no drift and covers no parameter."""
    if not isinstance(value, list):
        return None
    values = [_wire_float(v) for v in value]
    if any(v is _UNCARRIED for v in values):
        return None
    return [math.nan if v is None else v for v in values]


def _held_spread_table(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """A record's `replica_spread` when the column holds it: a map with at least one held entry, or
    an empty map. A map whose every entry is refused reads as no `replica_spread` (WAVE_AJ_CONTRACT.md,
    section 2: the column is null, and Rust reads no spread)."""
    table = _spread_table(record)
    if table is None or (table and all(_spread_values(v) is None for v in table.values())):
        return None
    return table


def _object(record: Mapping[str, Any], field: str) -> Mapping[str, Any]:
    """`record[field]` when it is an object, else an empty one. A field outside the identity fields
    that is not what its column holds is absent to the rules that read it, and never raised on
    (WAVE_AF_CONTRACT.md section 1; BUG-12): Rust's column is null for it."""
    value = record.get(field)
    return value if isinstance(value, Mapping) else {}


def _unchanged_names(record: Mapping[str, Any]) -> list[str] | None:
    """A record's `weights_unchanged` as its column holds it, a list of names, or None: a value that
    is not a list of strings (`true`, `[1]`) is no weight check, as Rust reads it (BUG-12)."""
    names = record.get("weights_unchanged")
    if isinstance(names, list) and all(isinstance(name, str) for name in names):
        return names
    return None


def _weight_check(record: Mapping[str, Any]) -> bool:
    """Whether a record is a weight check as both engines count one: `weight_norms` with at least
    one norm the column carries (a null counts, as Rust counts the entry)."""
    norms = record.get("weight_norms")
    return isinstance(norms, Mapping) and any(_wire_float(v) is not _UNCARRIED for v in norms.values())


def _held_update_sizes(record: Mapping[str, Any]) -> bool:
    """Whether a record carries `update_rms` as both engines count it: a map with at least one entry
    its column holds (`_wire_float`; a null counts, as Rust's map column keeps the entry). A map whose
    every entry is refused (a text that is not the sink's spelling, a bool, an integer too large for
    a float) is an absent key (WAVE_AJ_CONTRACT.md section 2; AQ5-D1): the column is null in Rust."""
    sizes = record.get("update_rms")
    return isinstance(sizes, Mapping) and any(_wire_float(v) is not _UNCARRIED for v in sizes.values())


SCORE_MIN_HISTORY = 10
SCORE_SCALE = 1.4826
_SCORE_WORDS = {
    "short_history": f"no score: fewer than {SCORE_MIN_HISTORY} earlier values",
    "no_dispersion": "no score: the earlier values had zero median absolute deviation",
}


def robust_score(value: float, window: Iterable[Any]) -> dict[str, Any]:
    """`{"score": number}`, or `{"score": None, "score_note": why}`: `(value - median) / (1.4826 *
    MAD)` over the finite values of `window`, which never holds `value` itself. With fewer than
    SCORE_MIN_HISTORY finite values the note is `short_history`; with a MAD of 0 (more than half the
    window one value) nothing is divided and the note is `no_dispersion`."""
    earlier = [v for v in (_ev_system._number(x) for x in window) if v is not None]
    if len(earlier) < SCORE_MIN_HISTORY:
        return {"score": None, "score_note": "short_history"}
    centre = _ev_system._median(earlier)
    spread = _ev_system._median([abs(v - centre) for v in earlier])
    if spread == 0:
        return {"score": None, "score_note": "no_dispersion"}
    return {"score": (value - centre) / (SCORE_SCALE * spread)}


def score_words(entry: Mapping[str, Any]) -> str | None:
    """What a reader shows for an entry's score: "score 31.2", or why there is none. None only
    when the entry has no `score` key at all (evidence written before it): a null score is
    never shown as 0, and its words are never left out."""
    if not isinstance(entry, Mapping) or "score" not in entry:
        return None
    score = _ev_system._number(entry.get("score"))
    if score is not None:
        return f"score {score:.1f}"
    return _SCORE_WORDS.get(entry.get("score_note"), "no score")  # type: ignore[arg-type]


def _with_score(entry: Mapping[str, Any]) -> str:
    """" (score 31.2)" after a printed ratio, or "" for an entry without the key."""
    words = score_words(entry)
    return f" ({words})" if words else ""


def scalar_context(records: list[dict[str, Any]], step: int) -> dict[str, dict[str, Any]]:
    """Values logged with `session.log` at `step`, each with the median of its finite
    values over the previous `SPIKE_WINDOW` records, so an incident shows what the loss did.
    A bool logged as a scalar is left out (DET-16): it is not a measurement, and the row sent
    to the Rust detectors, whose scalars are numbers, cannot carry it either. So is every other
    entry the `scalars` column cannot hold (`_wire_float`: a text other than the sink's "nan",
    "inf" and "-inf", an integer too large for a float, a list, an object) and a name Arrow cannot
    encode, and its siblings are kept, as Rust reads them (AQ5-D7, the author, Nov 26, 2026;
    `WAVE_AJ_CONTRACT.md` section 3). Before, such an entry was shown with its raw value. A null is
    no value, as in the median before it, and is left out too, as Rust's context skips the column's
    null (seed 3569, filed under AQ5-D7; before, it was shown as a value of None)."""
    return _ScalarContext().feed(records).context(step)


class _ScalarContext:
    """`scalar_context`'s state, fed the records that count in step order: each record's step, and
    the entries of its `scalars` (the values logged with `session.log`) that a context can name (a
    name Arrow can encode, a value the column carries: `scalar_context`'s own test), copied, so that
    an incident dated at any step, as some rules date one at the first step of what they found, gets
    the context `scalar_context` gives it. The record and its map are not kept.

    Kept per record: its step and two numbers (where its entries start, and the names it logged, each
    set of names once), 24 bytes; per entry: the value as a float, NaN when it is not a finite number
    (8 bytes), and one byte saying whether the value logged was that float, an integer (an exact one,
    up to 2**53) or another value (then kept itself, beside). With 50 scalars a step that is about
    0.5 kB a step (measured, Nov 30, 2026: see `RankJudge`)."""

    __slots__ = ("steps", "ordered", "layouts", "layout_of", "row_layout", "row_start", "numbers",
                 "kinds", "extras")

    def __init__(self) -> None:
        self.steps: Any = array("q")
        self.ordered = True
        self.layouts: list[tuple[tuple[str, ...], dict[str, int]]] = []
        self.layout_of: dict[tuple[str, ...], int] = {}
        self.row_layout = array("q")
        self.row_start = array("q")
        self.numbers = array("d")
        self.kinds = bytearray()
        self.extras: dict[int, Any] = {}

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_ScalarContext":
        steps, numbers, kinds = self.steps, self.numbers, self.kinds
        for record in records:
            step = record.get("step")
            if self.ordered and (type(step) is not int or (steps and step < steps[-1])):
                self.ordered = False
            if type(step) is not int and isinstance(steps, array):
                steps = self.steps = list(steps)
            steps.append(step)
            scalars = record.get("scalars")
            names: list[str] = []
            if isinstance(scalars, Mapping) and scalars:
                start = len(numbers)
                for name, value in scalars.items():
                    if value is None or _wire_float(value) is _UNCARRIED or not _encodable(name):
                        continue
                    names.append(name)
                    if type(value) is float and math.isfinite(value):
                        numbers.append(value)
                        kinds.append(0)
                    elif type(value) is int and -(2**53) <= value <= 2**53:
                        numbers.append(float(value))
                        kinds.append(1)
                    else:
                        finite = _ev_system._number(value)
                        numbers.append(math.nan if finite is None else finite)
                        kinds.append(2)
                        self.extras[len(numbers) - 1] = value
            if names:
                key = tuple(names)
                layout = self.layout_of.get(key)
                if layout is None:
                    layout = self.layout_of[key] = len(self.layouts)
                    self.layouts.append((key, {name: place for place, name in enumerate(key)}))
                self.row_layout.append(layout)
                self.row_start.append(start)
            else:
                self.row_layout.append(-1)
                self.row_start.append(0)
        return self

    def _index(self, step: Any) -> int | None:
        """The place of the first record at `step`, as `scalar_context` finds it."""
        steps = self.steps
        if self.ordered and type(step) is int:
            at = bisect.bisect_left(steps, step)
            return at if at < len(steps) and steps[at] == step else None
        return next((i for i, kept in enumerate(steps) if kept == step), None)

    def _value(self, place: int) -> Any:
        kind = self.kinds[place]
        if kind == 0:
            return self.numbers[place]
        return int(self.numbers[place]) if kind == 1 else self.extras[place]

    def context(self, step: Any) -> dict[str, dict[str, Any]]:
        index = self._index(step)
        if index is None or self.row_layout[index] < 0:
            return {}
        names, _ = self.layouts[self.row_layout[index]]
        start, numbers = self.row_start[index], self.numbers
        earlier = range(max(0, index - SPIKE_WINDOW), index)
        context = {}
        for offset, name in enumerate(names):
            before = []
            for row in earlier:
                layout = self.row_layout[row]
                if layout < 0:
                    continue
                place = self.layouts[layout][1].get(name)
                if place is not None:
                    number = numbers[self.row_start[row] + place]
                    if number == number:
                        before.append(number)
            context[name] = {"value": self._value(start + offset), "median_before": _ev_system._median(before) if before else None}
        return context


def _lr_list(record: Mapping[str, Any]) -> list[float] | None:
    """A record's `lr` list (one rate a parameter group), or None when it carries none, or one
    that is not a list of finite numbers."""
    lr = record.get("lr")
    if not isinstance(lr, list) or not lr:
        return None
    values = [_ev_system._number(v) for v in lr]
    return None if any(v is None for v in values) else values  # type: ignore[return-value]


ALL_RANKS = "all"
ALL_RANKS_VIEW = "all_ranks"


def _rank_key(look: Mapping[str, Any]) -> tuple[Any, ...]:
    """What a look of one rank says that a reader of the file would want to know changed:
    the rank's state and which report it is looking at, not how far the store has grown
    beside a report that is not current. A report is told by its `revision` (`read_server_report`:
    the SHA-256 of its text) as well as by its attempt, last step, steps and rebuilds, so one whose
    thresholds or incidents changed with none of those is news too (Dec 11, 2026)."""
    report = look.get("report") or {}
    return (look["state"], report.get("attempt"), report.get("last_step"), report.get("steps"), report.get("rebuilds"),
            look.get("revision"))


def _rank_ranges(ranks: Iterable[int], limit: int | None = None) -> str:
    """Ranks as ranges: `0-63`, `0-3, 5, 7-9`; with `limit`, the first that many ranges and a count. A rank that is
    not a whole number (a status's malformed entry) is shown as it is, after the numbers, once."""
    listed = list(ranks)
    whole = [r for r in listed if isinstance(r, int) and not isinstance(r, bool)]
    others = [r for r in listed if not (isinstance(r, int) and not isinstance(r, bool))]
    spans: list[list[int]] = []
    for number in sorted(set(whole)):
        if spans and number == spans[-1][1] + 1:
            spans[-1][1] = number
        else:
            spans.append([number, number])
    named = [(str(a) if a == b else f"{a}-{b}", b - a + 1) for a, b in spans]
    named += [(text, 1) for text in dict.fromkeys(str(r) for r in others)]
    shown = named if limit is None else named[:limit]
    text = ", ".join(said for said, _ in shown)
    hidden = sum(count for _, count in named[len(shown):])
    return text + (f", and {hidden} more" if hidden else "")


def _rank_order(rank: Any) -> tuple[int, int, str]:
    """A sort key for a status's rank: the whole numbers in order, then anything else by its text, never compared with
    a number."""
    return (0, rank, "") if isinstance(rank, int) and not isinstance(rank, bool) else (1, 0, repr(rank))


NO_PEER_WORDS = "one rank observed, zero peers compared"

UNREAD_SPREAD_STEPS_KEPT = 20


def _spread_table(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    found = record.get("replica_spread")
    return found if isinstance(found, Mapping) else None


AT_RISK = "at risk"
AT_RISK_UNIT = "rank-hours, one device a rank"
FROM_A_STORES_REPORT = "not available from a store's report"
_TS_NUMBER, _TS_MISSING, _TS_NOT_A_NUMBER = 0, 1, 2


class _Stamps:
    """The `ts` of each record that counts, fed in step order (`RankJudge._feed_rules`), for `compute_at_risk`: the
    record's step, its `ts` as a float, and one byte saying whether the record had a `ts` that is a finite number (a
    bool is not), had none, or had one that is not. 17 bytes a record; no record is kept."""

    __slots__ = ("steps", "stamps", "kinds", "ordered")

    def __init__(self) -> None:
        self.steps: Any = array("q")
        self.stamps: Any = array("d")
        self.kinds = bytearray()
        self.ordered = True

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_Stamps":
        for record in records:
            step = int(record["step"])
            if self.ordered and self.steps and step < self.steps[-1]:
                self.ordered = False
            self.steps.append(step)
            value = _ev_system._number(record["ts"]) if "ts" in record else None
            self.stamps.append(math.nan if value is None else value)
            self.kinds.append(_TS_MISSING if "ts" not in record else _TS_NUMBER if value is not None else _TS_NOT_A_NUMBER)
        return self

    def place(self, step: int) -> int | None:
        """The place of the first record at `step`, or None."""
        steps = self.steps
        if self.ordered:
            at = bisect.bisect_left(steps, step)
            return at if at < len(steps) and steps[at] == step else None
        return next((i for i, kept in enumerate(steps) if kept == step), None)

    def last(self) -> int | None:
        """The place of the rank's last record: the last fed at its greatest step, or None."""
        if not self.steps:
            return None
        if self.ordered:
            return len(self.steps) - 1
        top = max(self.steps)
        return max(i for i, kept in enumerate(self.steps) if kept == top)

    def why_not(self, place: int) -> str | None:
        """Why the `ts` at `place` cannot start or end a span, or None: none, not a number, or below the `ts` of the
        record fed before it (a clock that went backwards there)."""
        step, kind = self.steps[place], self.kinds[place]
        if kind == _TS_MISSING:
            return f"the record at step {step} has no ts"
        if kind == _TS_NOT_A_NUMBER:
            return f"the record at step {step} has a ts that is not a number"
        if place > 0 and self.kinds[place - 1] == _TS_NUMBER and self.stamps[place] < self.stamps[place - 1]:
            return f"the ts at step {step} is before the ts of the record before it (step {self.steps[place - 1]})"
        return None


def first_of_incidents(incidents: Iterable[Any]) -> Mapping[str, Any] | None:
    """The run's or rank's first incident, as the runs list picks it (`runs_rows._first`): of the incidents that are
    objects, the one with the smallest whole `step` (a step that is not one counts as after every step), the first
    listed on a tie. A `moe_imbalance` is dated by its `step`, the start of a router collapsed since its start, not its
    `reportable_step`. None when there is none. `evidence_summary.first_incident` is another thing: the MoE sample
    the `moe_imbalance` incident reports."""
    stepped = [i for i in incidents if isinstance(i, Mapping)]
    if not stepped:
        return None

    def step(incident: Mapping[str, Any]) -> float:
        value = incident.get("step")
        return value if isinstance(value, int) and not isinstance(value, bool) else math.inf

    return min(stepped, key=step)


def compute_at_risk(incidents: Iterable[Any], stamps: _Stamps,
                    observations: Container[str] = ()) -> dict[str, Any] | None:
    """The evidence's `compute_at_risk` for one rank (Dec 10, 2026): the
    hours from the `ts` of the record at the first incident's step (`first_of_incidents`, over the evidence's final
    incidents but those whose kind is in `observations`) to the `ts` of the rank's last record (the one at its greatest step, not the greatest `ts`, so that a
    clock gone backwards is seen), as one device's hours, labelled `at risk`. Compute since an incident is at risk:
    it counts as wasted only once the run is abandoned or rolled back past it, which nothing in the records says, so
    the word is never used here.

    `observations` are the kinds of the class `observation` but a stalled job and a silent rank
    (`evidence_kinds.no_compute_at_risk_kinds`, given by the caller, since this module imports no later one): an
    observation claims no failure, so no compute is at risk since one, and a rank whose only incidents are such has none (Dec 13, 2026, when `grad_spike` became an observation;
    docs/adr/sdk-evidence/grad-spike-an-observation.md). Until then the first incident of any class started the span.

    None with no incident. `hours` is None, with `reason`, where the first incident has no whole step, no record of the
    rank is at it, either end's `ts` is missing, not a finite number or below the `ts` of the record before it, or the
    last record's `ts` is before the first's: never a number made from such a `ts`. A record's `ts` is Unix seconds
    from its own host's clock."""
    first = first_of_incidents(i for i in incidents if not (isinstance(i, Mapping) and i.get("kind") in observations))
    if first is None:
        return None
    since = first.get("step")
    whole = isinstance(since, int) and not isinstance(since, bool)
    found: dict[str, Any] = {"label": AT_RISK, "hours": None, "since_step": since if whole else None,
                             "since_ts": None, "until_step": None, "until_ts": None, "incident": first.get("kind")}
    if not whole:
        found["reason"] = "the first incident has no step"
        return found
    at, end = stamps.place(since), stamps.last()
    if at is None or end is None:
        found["reason"] = f"no record of this rank is at step {since}, where the first incident is dated"
        return found
    found["until_step"] = stamps.steps[end]
    for place, key in ((at, "since_ts"), (end, "until_ts")):
        if stamps.kinds[place] == _TS_NUMBER:
            found[key] = stamps.stamps[place]
    why = stamps.why_not(at) or stamps.why_not(end)
    if why is None and found["until_ts"] < found["since_ts"]:
        why = (f"the ts of the last record (step {found['until_step']}) is before the ts at step {since}: the clock"
               " went backwards")
    if why is not None:
        found["reason"] = why
        return found
    found["hours"] = (found["until_ts"] - found["since_ts"]) / 3600.0
    return found


def run_compute_at_risk(per_rank: Mapping[int, Mapping[str, Any]], unknown: Iterable[int] = (),
                        observations: Container[str] = ()) -> dict[str, Any] | None:
    """The run's `compute_at_risk` from one evidence per rank: the ranks' hours summed as rank-hours, one device a
    rank, with the run's first incident (`since_step`, `since_rank`: the smallest `since_step` of the ranks, the lowest
    rank on a tie). Each rank counts from its own first incident: its `ts` are its own host's clock, and two hosts'
    clocks are not compared. A rank whose evidence holds no incident is listed as `ranks_without_incident` and not
    counted. It does not read the run's hardware from the manifest, so a rank is one device. None when no rank has an
    incident. `unknown` are the run's ranks with no evidence (`combine_rank_evidence`'s unknown ranks): listed as
    `ranks_unknown`, since nothing is known of their incidents or their hours, and not counted.

    `rank_hours` is None, with `reason` naming each rank, where a rank with an incident has no number: its `hours` is
    None, or its evidence has no `compute_at_risk` (read from a store's report, `detection.source` `server`, which
    carries none; or another evidence without the key). Never a partial total. A rank whose only incidents are of a
    kind in `observations` (as `compute_at_risk` takes them) counts as one without an incident."""
    counted: dict[str, float] = {}
    without: list[int] = []
    store: list[int] = []
    other: list[str] = []
    first: tuple[int, int] | None = None
    for number in sorted(per_rank):
        evidence = per_rank[number]
        if "compute_at_risk" not in evidence:
            if not any(not (isinstance(i, Mapping) and i.get("kind") in observations)
                       for i in evidence.get("incidents") or ()):
                without.append(number)
            elif (evidence.get("detection") or {}).get("source") == "server":
                store.append(number)
            else:
                other.append(f"rank {number}: its evidence has no compute_at_risk")
            continue
        found = evidence["compute_at_risk"]
        if not isinstance(found, Mapping):
            without.append(number)
            continue
        since = found.get("since_step")
        if isinstance(since, int) and not isinstance(since, bool) and (first is None or (since, number) < first):
            first = (since, number)
        hours = found.get("hours")
        if isinstance(hours, (int, float)) and not isinstance(hours, bool):
            counted[str(number)] = float(hours)
        else:
            other.append(f"rank {number}: {found.get('reason') or 'no hours'}")
    if not counted and not store and not other:
        return None
    reasons = ([f"rank{'s' if len(store) != 1 else ''} {_rank_ranges(store, 8)}: {FROM_A_STORES_REPORT}"]
               if store else []) + other
    out: dict[str, Any] = {"label": AT_RISK, "unit": AT_RISK_UNIT,
                           "rank_hours": None if reasons else sum(counted.values()),
                           "since_step": first[0] if first is not None else None,
                           "since_rank": first[1] if first is not None else None,
                           "ranks": counted, "ranks_without_incident": without}
    unknown = sorted(n for n in unknown if isinstance(n, int) and not isinstance(n, bool))
    if unknown:
        out["ranks_unknown"] = unknown
    if reasons:
        out["reason"] = "; ".join(reasons)
    return out
