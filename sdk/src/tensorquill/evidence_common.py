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
from typing import Any, Iterable, Mapping

from .flight import _encodable
from .evidence_system import _median, _number as _finite


OVERLOAD_THRESHOLD = 0.35
DRIFT_TOLERANCE = 1e-6
# An expert is starved when its share of a router's assignments, summed over the last
# STARVE_WINDOW samples, stays below STARVE_RATIO of an even share. A single step with no
# tokens is ordinary noise; hundreds of near-empty steps in a row are not.
STARVE_WINDOW = 50
STARVE_RATIO = 0.1
# Skip the check until an even share would have received this many assignments in the
# window, so that small routers and short runs are not judged on noise.
STARVE_MIN_EXPECTED = 100
# Top-k routers (k >= 3): no expert can take more than 1/k of the assignments, and in
# trained models some experts are picked by nearly every token, while with small batches
# single experts often jump to most tokens for one step. So a fixed share threshold either
# never fires or fires on healthy layers. Instead the router's diversity must fall below
# DIVERSITY_DROP times its median over the previous OVERLOAD_WINDOW unflagged samples.
# The overloaded experts are then those whose fraction of tokens rose by at least
# OVERLOAD_JUMP over their average in that window. On a healthy Granite run the lowest
# diversity ratio seen was 0.82, and the seeded collapse fell to 0.29.
DIVERSITY_DROP = 0.6
OVERLOAD_JUMP = 0.25
OVERLOAD_MIN_HISTORY = 10
OVERLOAD_WINDOW = 50
# A gradient-norm spike is a step whose total norm is at least SPIKE_FACTOR times the
# median of the previous SPIKE_WINDOW recorded steps (once SPIKE_MIN_HISTORY are known).
SPIKE_FACTOR = 5.0
SPIKE_WINDOW = 50
SPIKE_MIN_HISTORY = 10
# A single parameter's gradient norm at SPIKE_FACTOR times its own median is ordinary: on healthy
# Granite 3.0 1B captures recorded on GPUs on Nov 15, 2026 (six of them, the rule chosen on two) it
# happened 277 to 473 times in 650 steps of 218 parameters, twice in a row 2 to 15 times, and three
# times in a row never, while every seeded fault held it from its seeded step on. So a
# parameter is reported on its own only when it stays there this many consecutive training steps.
# A step with no usable gradient for that parameter ends the run.
SPIKE_SUSTAIN = 3
# A jump in the size of the optimizer's update (`update_spike`), by the rule of Altenbernd et
# al. (arXiv 2604.00726, eqs. 8 to 13). R is the largest RMS update over the parameters on a
# step (`update_rms`, with `init(..., updates=True)`), taken on both steps over the parameters
# both name (L13). A step is flagged when R changed from
# the step before by more than `baseline / (UPDATE_ALPHA * sqrt(rise))`: `rise` is how far the
# total gradient norm before clipping rose from the step before (a norm that did not rise
# flags nothing), and `baseline` is the mean of that change over the last UPDATE_WINDOW steps
# that could be compared and were not flagged (the `update_window` option). The paper takes
# the mean once, over the run's learning-rate warm-up, which a reader of the records does not
# know. A mean frozen after a fixed number of steps flagged a clean toy run whose warm-up was
# longer than it; the mean of the last steps did not (Decisions: "update_spike").
UPDATE_ALPHA = 0.05
UPDATE_WINDOW = 100
# Activation detectors compare each watched module with its own history, because trained
# LLMs carry large outliers by design: on healthy Granite the largest value in middle
# blocks was 740-840 times the standard deviation. Healthy Granite (650 steps, 24 blocks)
# peaked at 2.2x for one-step jumps and 1.27x for drift, so these leave a wide margin.
ACT_SPIKE_FACTOR = 5.0  # abs_max or std vs the median of the previous ACT_WINDOW records
ACT_WINDOW = 50
ACT_MIN_HISTORY = 10
ACT_DRIFT_FACTOR = 3.0  # recent median of std or abs_max/std vs the ACT_WINDOW records before them
ACT_RECENT = 10
ACT_DEAD_RISE = 0.25  # zero fraction above its baseline, as a recent median
# Records a module needs before drift is judged: the ACT_WINDOW of the baseline and the ACT_RECENT
# after it, with the module's first ACT_WINDOW records before both (rules contract, part 2).
ACT_DRIFT_NEEDS = 2 * ACT_WINDOW + ACT_RECENT
# Attention rules over the probe's per-head statistics (`probe=`, every `probe_every` steps,
# 1,000 by default). Probes are sparse, so each attention module (a block's attention call) is
# judged against the median of its own last ATTN_WINDOW earlier probes that showed nothing,
# from its ATTN_MIN_HISTORY-th probe on, and a change counts only when it holds on ATTN_SUSTAIN
# probes in a row (dated at the first). With the defaults nothing can be reported before a
# module's fourth probe: its first two fill the baseline, the third is the first one judged,
# and the fourth confirms it. The capture probes on every `probe_every`-th step it commits,
# counting from 1, so with 1,000 that is the 4,000th step of a run's first attempt (the
# incident is then dated at the third probe, the 3,000th). Until then the attention kinds are
# `checked` without enough history (`kind_checks`), which does not degrade the run.
# Calibrated on SmolLM2-360M fine-tunes (seeded and healthy probes)
# and on tiny Llamas trained from scratch on CPU; see the plan's decision of Nov 16, 2026.
ATTN_MIN_HISTORY = 2
ATTN_WINDOW = 5
ATTN_SUSTAIN = 2
ATTN_COLLAPSE_RATIO = 0.5  # the layer's mean entropy share at or below this times its baseline
ATTN_UNIFORM = 0.98  # the layer's mean entropy share at or above this (1.0 is uniform) ...
ATTN_UNIFORM_RISE = 0.2  # ... having risen at least this much above its baseline
ATTN_LOGIT_FACTOR = 2.0  # the layer's largest pre-softmax logit at or above this times its baseline
ATTN_KINDS = ("attention_collapse", "attention_uniform", "attention_logit_growth")
ATTN_MODULES = 20  # modules listed in one incident; `affected` counts them all
# A parameter is reported as not updating once its weights are exactly unchanged on this
# many weight checks in a row while it has a gradient. Checks run every 50 steps by default.
STALL_STEPS = 3
STALL_ONSETS = 20  # onsets listed in one incident; `onsets_omitted` counts the rest
# Routing entropy collapse (`routing_entropy_collapse`, from `token_entropy`, `init(token_entropy=True)`): a
# router's share, its mean token entropy over ln(n_experts) (1.0 is uniform over its experts), at or below
# ENTROPY_COLLAPSE_RATIO times its baseline on ENTROPY_SUSTAIN of its records in a row. The baseline is the median
# of its last ENTROPY_WINDOW records that were not flagged, once ENTROPY_MIN_HISTORY of them exist, and starts
# again at each attempt. First values, not calibrated on this quantity: the ratio is the attention entropy
# share's (ATTN_COLLAPSE_RATIO), the windows `moe_imbalance`'s (OVERLOAD_WINDOW, OVERLOAD_MIN_HISTORY) and the
# run the gradient rule's (SPIKE_SUSTAIN). No kept capture holds token entropy: they were tried on a seeded
# collapse of a CPU toy router and on healthy CPU toys only (tests/test_routing_entropy_rule.py).
ENTROPY_COLLAPSE_RATIO = 0.5
ENTROPY_WINDOW = 50
ENTROPY_MIN_HISTORY = 10
ENTROPY_SUSTAIN = 3
ENTROPY_ROUTERS = 20  # routers listed in one incident; `routers_total` counts them all
# A run of flagged records is three of the router's own judged records in a row; more than this many recorded steps
# on which the router was not judged (absent, read from no token, not a mean entropy) between two of them break it.
ENTROPY_GAP = 10
ENTROPY_STEPS_SHOWN = 5  # a router's first steps not judged named in the not_checked entry, with its last
# Loss scaling (first guesses): GradScaler skips a few steps in a row at the start while it
# halves its initial 65,536 scale, so only a longer run of skips, or a scale below 1 (the
# gradients overflow even unscaled), is reported.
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


# What the typed columns of `flight.py` carry (wave AJ, lane AJ-2; OPEN_BUGS.md section 15, A4, A5,
# A9). A map entry the column cannot hold is not read on its record by either engine: in Rust it
# never reaches the column (lane AJ-1), and here it is skipped where it is read. The rest of the
# map is judged as before. The records of `load_records` are JSON, so a tuple is never among them;
# a tuple given to these readers directly is not a list, as `flight.py` refuses it, so the SDK in
# either mode reads the same records alike. No reader here ever promised a tuple.
_INT64 = (-(2**63), 2**63 - 1)
_WIRE_NON_FINITE = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}  # as JsonlSink writes them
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
    except OverflowError:  # an integer past a float's range reads as infinite in Rust: not finite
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


# The score beside a ratio (DETECTOR_RULES_CONTRACT.md, part 1): how far a value is from the
# median of the earlier values its ratio was taken against, in units of their spread. A
# description only: no rule reads it.
SCORE_MIN_HISTORY = 10  # earlier finite values a score needs
SCORE_SCALE = 1.4826  # the median absolute deviation to a standard deviation, for normal data
_SCORE_WORDS = {
    "short_history": f"no score: fewer than {SCORE_MIN_HISTORY} earlier values",
    # Not "the earlier values did not vary": six equal values and four others have a zero MAD.
    "no_dispersion": "no score: the earlier values had zero median absolute deviation",
}


def robust_score(value: float, window: Iterable[Any]) -> dict[str, Any]:
    """`{"score": number}`, or `{"score": None, "score_note": why}`: `(value - median) / (1.4826 *
    MAD)` over the finite values of `window`, which never holds `value` itself. With fewer than
    SCORE_MIN_HISTORY finite values the note is `short_history`; with a MAD of 0 (more than half the
    window one value) nothing is divided and the note is `no_dispersion`."""
    earlier = [v for v in (_finite(x) for x in window) if v is not None]
    if len(earlier) < SCORE_MIN_HISTORY:
        return {"score": None, "score_note": "short_history"}
    centre = _median(earlier)
    spread = _median([abs(v - centre) for v in earlier])
    if spread == 0:
        return {"score": None, "score_note": "no_dispersion"}
    return {"score": (value - centre) / (SCORE_SCALE * spread)}


def score_words(entry: Mapping[str, Any]) -> str | None:
    """What a reader shows for an entry's score: "score 31.2", or why there is none. None only
    when the entry has no `score` key at all (evidence written before it): a null score is
    never shown as 0, and its words are never left out."""
    if not isinstance(entry, Mapping) or "score" not in entry:
        return None
    score = _finite(entry.get("score"))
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
        self.steps: Any = array("q")  # a list instead once a step is not an int
        self.ordered = True  # every step an int, none below the one before: found by bisection
        self.layouts: list[tuple[tuple[str, ...], dict[str, int]]] = []  # each set of names, with each name's place
        self.layout_of: dict[tuple[str, ...], int] = {}
        self.row_layout = array("q")  # -1: nothing a context can name
        self.row_start = array("q")
        self.numbers = array("d")
        self.kinds = bytearray()  # 0: the float itself, 1: an integer, 2: another value (`extras`)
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
                        finite = _finite(value)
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
                    if number == number:  # not NaN: a finite number
                        before.append(number)
            context[name] = {"value": self._value(start + offset), "median_before": _median(before) if before else None}
        return context


def _lr_list(record: Mapping[str, Any]) -> list[float] | None:
    """A record's `lr` list (one rate a parameter group), or None when it carries none, or one
    that is not a list of finite numbers."""
    lr = record.get("lr")
    if not isinstance(lr, list) or not lr:
        return None
    values = [_finite(v) for v in lr]
    return None if any(v is None for v in values) else values  # type: ignore[return-value]


ALL_RANKS = "all"
ALL_RANKS_VIEW = "all_ranks"


def _rank_key(look: Mapping[str, Any]) -> tuple[Any, ...]:
    """What a look of one rank says that a reader of the file would want to know changed:
    the rank's state and which report it is looking at, not how far the store has grown
    beside a report that is not current."""
    report = look.get("report") or {}
    return (look["state"], report.get("attempt"), report.get("last_step"), report.get("steps"), report.get("rebuilds"))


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


# What is said of a cross-rank kind when one rank was observed (STEP_AND_EVIDENCE_CONTRACT.md,
# section 2, and REPLICA_OBSERVATION_CONTRACT.md, section 4a): it was compared with nothing, and is
# never said to agree.
NO_PEER_WORDS = "one rank observed, zero peers compared"

# Of a rank's rows whose extra_json was not read and whose typed spread is over the tolerance, how many of its
# lowest steps the comparison keeps with the parameters they put over (`_ReplicaObservations.unread_over`); the rest
# are counted, with their first and last step (`not_raised_more`), so that a rank whose every row was not read keeps,
# and its object lists, a bounded share whatever its steps and parameters. The lowest steps, so that what is kept is
# the same whatever order and chunks the rows came in.
UNREAD_SPREAD_STEPS_KEPT = 20


def _spread_table(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    found = record.get("replica_spread")
    return found if isinstance(found, Mapping) else None
