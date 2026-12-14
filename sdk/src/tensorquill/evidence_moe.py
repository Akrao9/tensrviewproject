"""The MoE routing rules: an overloaded expert (`moe_imbalance`, `_jump_overloaded`), starved experts, a
router's token entropy collapsing (`routing_entropy_collapse`), the routers' top-k and sizes, how the counts reached
the capture (`moe_source`), routers refused or not read (`routers_refused`, `routers_not_read_entry`), the
per-step MoE samples (`_MoeSamples`) and a router flagged in the state it started in (`_RouterStarts`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`. It must not
import `evidence`, nor a module after it in the order `evidence.py`'s docstring gives.
"""

from __future__ import annotations

import copy
import functools
import math
from collections import deque
from typing import Any, Iterable, Mapping

from .evidence_system import _median, _number as _finite
from .evidence_common import (
    DIVERSITY_DROP, ENTROPY_COLLAPSE_RATIO, ENTROPY_GAP, ENTROPY_MIN_HISTORY, ENTROPY_ROUTERS, ENTROPY_STEPS_SHOWN,
    ENTROPY_SUSTAIN, ENTROPY_WINDOW, OVERLOAD_JUMP, OVERLOAD_MIN_HISTORY, OVERLOAD_THRESHOLD, OVERLOAD_WINDOW,
    STARVE_MIN_EXPECTED, _UNCARRIED, _recorded_diversity, _router_counts, _router_total, layer_entries, robust_score,
)


def effective_overload_threshold(
    n_experts: int,
    routed_tokens: int,
    base_threshold: float = OVERLOAD_THRESHOLD,
) -> float:
    """Calibrate the overload share threshold for router size and sample count.

    Keeps `base_threshold` (0.35) for large routers and token counts (such as the 128-expert
    bake-off and 8-expert toy run), while raising the bar when `1 / n_experts` is already
    near or above `base_threshold` (e.g. 2- or 3-expert routers) or when `routed_tokens` is
    small enough that multinomial noise is large.
    """
    if n_experts <= 1 or routed_tokens <= 0:
        return 1.0
    mean_share = 1.0 / n_experts
    se_share = math.sqrt(mean_share * (1.0 - mean_share) / routed_tokens)
    return max(base_threshold, 1.5 * mean_share, mean_share + 3.0 * se_share)


UNIFORM_CROSSING_LIMIT = math.erfc(3.0 / math.sqrt(2.0)) / 2.0


@functools.lru_cache(maxsize=4096)
def uniform_crossing_chance(n_experts: int, top_k: int, assignments: int, threshold: float) -> float:
    """The chance that a router of `n_experts` routing `assignments // top_k` tokens at random, each to `top_k`
    distinct experts, gives some expert a share of the assignments above `threshold`: `n_experts` times the exact
    binomial tail of one expert's count (`Binomial(tokens, top_k / n_experts)` at or above the first count over
    `threshold * assignments`), at most 1.

    `moe_imbalance`'s share threshold for a top-1 or top-2 router (`effective_overload_threshold`) is an even share
    plus three standard deviations, or more: it claims uniform routing crosses it on at most 0.135% of steps
    (`UNIFORM_CROSSING_LIMIT`, the normal tail at three standard deviations). With few assignments an expert's count
    is far from normal and that claim fails (`imbalance_step_judged`, since Dec 13, 2026). The largest count where it
    is above the limit, at the default threshold: with 8 experts 28 assignments at top-2 (26 is within it) and 37 at
    top-1; with 16 experts 16 and 19; with 32 experts 10 and 14; with 64 or 128 experts 8; with 256 experts 4 and 5;
    with 2 experts at top-1, 41; with 4 experts at top-2 none, and at top-1 154, as its threshold there is only 1.5
    times an even share. With 8 experts at top-2 and 16 assignments (one sequence of 8 tokens) the chance is 3.4%. Measured with the rule before this change on CPU (Dec 13, 2026; 2,000 to 20,000
    uniformly routed steps each): about 3% of steps flagged at 8 or 16 assignments with 8 experts at top-2, and 0.0 to
    0.22% at the first counts within the limit (8 experts at top-2 and top-1, 4, 16 and 32 at top-1); with 32, 64 and 128
    experts no step was flagged at 34, 70 and 142 assignments or more. A threshold no expert can pass (a share
    over 1 / top_k) gives 0."""
    tokens = assignments // top_k if top_k > 0 else 0
    if n_experts <= 1 or tokens <= 0:
        return 0.0
    first = math.floor(threshold * assignments) + 1
    if first > tokens:
        return 0.0
    pick = top_k / n_experts
    if pick >= 1.0:
        return 1.0
    log_pick, log_rest, log_all = math.log(pick), math.log1p(-pick), math.lgamma(tokens + 1)
    tail = 0.0
    for count in range(first, tokens + 1):
        term = math.exp(log_all - math.lgamma(count + 1) - math.lgamma(tokens - count + 1)
                        + count * log_pick + (tokens - count) * log_rest)
        tail += term
        if term <= tail * 1e-16:
            break
    return min(1.0, n_experts * tail)


def imbalance_step_judged(n_experts: int, top_k: int, assignments: int, threshold: float) -> bool:
    """Whether `moe_imbalance` judges a router's step (since Dec 13, 2026). A top-k router of three or more is always
    judged: its rule reads a drop against the router's own past, not a share against uniform routing. A top-1 or
    top-2 router's step is passed over only when both say its threshold, an even share plus three standard deviations
    or more, cannot mean what it claims:

    - the step holds fewer than `9 * (n_experts - 1)` assignments, where an expert's mean count under uniform routing
      is less than three of its standard deviations above zero (`A p < 3 sqrt(A p (1 - p))` with `p = 1 / n`), so
      the normal picture the threshold is built on does not hold: 63 assignments for 8 experts, 279 for 32;
    - and, exactly, uniform routing would put some expert over the threshold more often than the 0.135% that three
      standard deviations claim (`uniform_crossing_chance`).

    The second keeps the steps of a router of many experts whose threshold is the flat 0.35, far above the spread:
    with 32, 64 and 128 experts the rule flagged no uniformly routed step at 34, 70 and 142 assignments or more
    (CPU, Dec 13, 2026), all under `9 * (n_experts - 1)`."""
    if top_k > 2 or assignments >= 9 * (n_experts - 1):
        return True
    return uniform_crossing_chance(n_experts, top_k, assignments, threshold) <= UNIFORM_CROSSING_LIMIT


IMBALANCE_TRAFFIC_CHECK = "imbalance_traffic"


def _traffic_low(sample: Mapping[str, Any]) -> bool:
    """Whether `moe_imbalance` passed over this sample for its traffic (`uniform_crossing_chance`)."""
    rule = sample.get("overload_rule")
    return isinstance(rule, Mapping) and rule.get("rule") == "traffic"


def _dead_experts_significant(
    n_experts: int,
    routed_tokens: int,
    overloaded: list[int],
    dead_count: int = 0,
    diversity: float = 1.0,
) -> bool:
    if n_experts <= 1 or routed_tokens <= 0 or dead_count <= 0:
        return False
    if overloaded:
        return True
    expected_empty = n_experts * ((1.0 - 1.0 / n_experts) ** routed_tokens)
    if expected_empty >= 0.01:
        return False
    return (dead_count / n_experts) >= 0.25 or diversity < 0.5


def name_routers_not_judged(checks: dict[str, dict[str, Any]], not_checked: Iterable[Mapping[str, Any]]) -> None:
    """Name the routers a `starve_traffic` entry of `not_checked` with coverage "partial" lists on the
    `starved_experts` entry of `checks`, and those an `imbalance_traffic` entry lists on the `moe_imbalance`
    entry, as `routers_not_judged`, when the kind is not itself `unavailable`, as `modules_not_judged` names an
    activation kind's modules."""
    items = [item for item in not_checked if isinstance(item, Mapping)]
    for kind, name in (("starved_experts", "starve_traffic"), ("moe_imbalance", IMBALANCE_TRAFFIC_CHECK)):
        names = sorted({str(router) for item in items if item.get("check") == name and item.get("coverage") == "partial"
                        for router in item.get("routers") or ()})
        check = checks.get(kind)
        if names and isinstance(check, dict) and check.get("value") != "unavailable":
            check["routers_not_judged"] = names


def _mark_starved(samples: list[dict[str, Any]], window: int, ratio: float) -> None:
    """Set `sample["starved"]` from each router's trailing window of `window` samples."""
    _StarvedMarks(window, ratio).feed(samples)


class _StarvedMarks:
    """`_mark_starved`'s state: each router's trailing window, so that the samples of later records
    can be marked as they come (`feed`, in step order), as `_GradSpikes` is fed (lane AD11). A sample
    is marked when it is fed and never again: the window ends at it.

    Also, per router, how many full windows were judged and the first of those passed over because
    fewer than STARVE_MIN_EXPECTED tokens were expected an expert (`low`, `judged`), for `entry`."""

    __slots__ = ("window", "ratio", "layers", "low", "judged")

    def __init__(self, window: int, ratio: float) -> None:
        self.window, self.ratio = window, ratio
        self.layers: dict[Any, tuple[list[dict[str, Any]], list[int], int]] = {}
        self.low: dict[str, int] = {}
        self.judged: dict[str, int] = {}

    def entry(self) -> dict[str, Any] | None:
        """The `starve_traffic` entry of `not_checked` (validation finding, Dec 12, 2026): each router whose every
        full window was passed over for traffic, with the first such step, so `starved_experts` is not read as
        judged clean there. With no router judged on any window, the entry names the kind, which reads
        `unavailable`; while another router was judged, coverage is `partial` and the kind stays `checked`, as the
        `layers` entry is. None when no router had a full window passed over without one judged."""
        names = sorted(name for name, step in self.low.items() if not self.judged.get(name))
        if not names:
            return None
        read = any(self.judged.values())
        return {
            "check": "starve_traffic",
            "coverage": "partial" if read else "none",
            **({} if read else {"kinds": ["starved_experts"]}),
            "routers": names,
            "step": min(self.low[name] for name in names),
            "reason": "; ".join(f"router {name}: every window of {self.window} steps expected fewer than"
                                f" {STARVE_MIN_EXPECTED} tokens an expert, so starvation was not judged" for name in names),
        }

    def feed(self, samples: Iterable[dict[str, Any]]) -> None:
        window, ratio, layers = self.window, self.ratio, self.layers
        for sample in samples:
            sample["starved"] = []
            if sample.get("missing") or sample["routed_tokens"] <= 0:
                continue
            recent, sums, tokens = layers.get(sample["layer"], ([], [], 0))
            counts = sample["counts"]
            if len(sums) != len(counts):
                recent, sums, tokens = [], [0] * len(counts), 0
            recent.append(sample)
            sums = [a + b for a, b in zip(sums, counts)]
            tokens += sample["routed_tokens"]
            if len(recent) > window:
                old = recent.pop(0)
                sums = [a - b for a, b in zip(sums, old["counts"])]
                tokens -= old["routed_tokens"]
            layers[sample["layer"]] = (recent, sums, tokens)
            even = 1.0 / len(counts)
            if len(recent) < window:
                continue
            name = str(sample.get("router", sample["layer"]))
            if tokens * even < STARVE_MIN_EXPECTED:
                self.low.setdefault(name, int(sample["step"]))
                continue
            self.judged[name] = self.judged.get(name, 0) + 1
            dead = set(sample["dead"])
            sample["starved"] = [
                expert
                for expert, total in enumerate(sums, 1)
                if total / tokens < ratio * even and expert not in dead
            ]
            sample["starved_shares"] = {
                str(expert): sums[expert - 1] / tokens for expert in sample["starved"]
            }


def detect_starved_experts(samples: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return every starved expert with the first step it was flagged, or None."""
    state = _StarvedFirsts()
    state.feed(samples)
    return state.result()


class _StarvedFirsts:
    """`detect_starved_experts`'s state: the first step each expert was flagged, fed samples in
    step order (lane AD11)."""

    __slots__ = ("first",)

    def __init__(self) -> None:
        self.first: dict[tuple[int, int], dict[str, Any]] = {}

    def feed(self, samples: Iterable[Mapping[str, Any]]) -> None:
        first = self.first
        for sample in samples:
            for expert in sample.get("starved", ()):
                key = (sample["layer"], expert)
                if key not in first:
                    first[key] = {
                        "layer": sample["layer"],
                        "router": sample.get("router"),
                        "expert": expert,
                        "step": sample["step"],
                        "window_share": sample["starved_shares"][str(expert)],
                    }

    def result(self) -> dict[str, Any] | None:
        if not self.first:
            return None
        experts = sorted(copy.deepcopy(list(self.first.values())), key=lambda e: (e["window_share"], e["layer"], e["expert"]))
        return {"kind": "starved_experts", "step": min(e["step"] for e in experts), "experts": experts}


ENTROPY_CHECK = "token_entropy"


ENTROPY_ABOVE = 1e-6


def _entropy_idle(entry: Any) -> str | None:
    """What a router's `token_entropy` entry says when it is the capture's mark of a step with no token read from its
    logits (`{"mean": None, "tokens": 0, "called": ..., "held": ...}`): None when it is not one, else "held" (its
    forwards were held as possible evaluations and none counted), "called" (counted, on no token) or "never"."""
    if isinstance(entry, Mapping) and entry.get("mean") is None and type(entry.get("tokens")) is int \
            and entry["tokens"] == 0:
        return "held" if entry.get("held") is True else "called" if entry.get("called") is True else "never"
    return None


def _entropy_mean(entry: Any) -> float | None:
    """A router's `token_entropy` entry as the rule reads it: its `mean` when that is a finite number at or above 0
    (a bool is no number) and `tokens` an integer above 0, else None. A mean above ln(n_experts) is refused where
    the size is known (`_RoutingEntropy`)."""
    if not isinstance(entry, Mapping):
        return None
    tokens = entry.get("tokens")
    if type(tokens) is not int or tokens <= 0:
        return None
    mean = _finite(entry.get("mean"))
    return mean if mean is not None and mean >= 0 else None


class _EntropySeries:
    """One router's token entropy share: its baseline (the shares of its records not flagged, the last
    ENTROPY_WINDOW of them) and its run of flagged records (the place among every recorded step of its last judged
    record, the run's length and its first record's numbers)."""

    __slots__ = ("baseline", "last", "length", "onset")

    def __init__(self) -> None:
        self.baseline: deque[float] = deque(maxlen=ENTROPY_WINDOW)
        self.last, self.length = -2, 0
        self.onset: dict[str, Any] = {}


def _steps_words(count: int, at: Mapping[str, Any]) -> str:
    """`step 15`, `steps 3, 7 and 8`, or `steps 14, 15, 16, 17, 18, ... and 24`: the first steps not judged and
    the last, of `count`."""
    shown = [str(step) for step in at["first"]]
    if count > len(shown):
        shown.append(("... and " if count > len(shown) + 1 else "") + str(at["last"]))
    if len(shown) == 1:
        return f"step {shown[0]}"
    if not shown[-1].startswith("..."):
        return f"steps {', '.join(shown[:-1])} and {shown[-1]}"
    return f"steps {', '.join(shown[:-1])}, {shown[-1]}"


ENTROPY_PROBABILITIES_WORDS = "its output reads as probabilities"


def _entropy_refusals(records: Iterable[Mapping[str, Any]]) -> set[tuple[Any, str]]:
    """(attempt, router) of every refusal as probabilities the records hold (`token_entropy_refused`): the router's
    entries of that attempt were never logits' entropy, those before the refusal included. A router refused for
    another reason keeps the entries it had (its logits were read until then), as its counts do."""
    found: set[tuple[Any, str]] = set()
    for record in records:
        said = record.get("token_entropy_refused")
        if isinstance(said, Mapping):
            found.update((record.get("attempt", 0), str(name)) for name, why in said.items()
                         if str(why).startswith(ENTROPY_PROBABILITIES_WORDS))
    return found


class _RoutingEntropy:
    """`routing_entropy_collapse`'s state, fed the records that count in step order.

    Each router's share on a record is its `token_entropy` mean over ln(n_experts), n_experts being the
    router's size in the run (`_router_sizes`, a whole-run fact, the same for every record). It is judged against
    the router's baseline, the median of its last ENTROPY_WINDOW records that were not flagged, once
    ENTROPY_MIN_HISTORY of them exist; before that the record goes into the baseline. A record is flagged when its
    share is at most ENTROPY_COLLAPSE_RATIO times a baseline above 0, and stays out of the baseline. The incident
    is raised once ENTROPY_SUSTAIN records in a row are flagged, dated at the first of them, and confirmed at the
    last: "in a row" counts that router's own judged records, whatever other routers did, so one of its records
    judged and not flagged breaks the run, and so does a stretch of more than ENTROPY_GAP recorded steps on which it
    was not judged (absent, read from no token, an entry that is not a mean entropy) between two flagged records.
    A new attempt starts every router's baseline and run again, as the stall streaks do. One incident, at the first record that confirms any run: its first router, and up to
    ENTROPY_ROUTERS routers confirmed there (`routers_total` counts them all).

    n_experts is the largest size the run's `moe` counts give the router, so a router whose size changed mid-run
    is judged on its largest throughout. An entry is judged only when its mean is a finite number from 0 to
    ln(n_experts) (a share up to 1 + ENTROPY_ABOVE, for float32 rounding) over a whole number of tokens.

    What could not be judged is the `token_entropy` entry of `not_checked` (`entry`): each router the capture
    refused (`token_entropy_refused`, once, with why); each router that carried token entropy and whose number of
    experts no record gives (no `moe` entry for it, so no share), or gives as fewer than two; each router with
    records whose entry could not be judged (a NaN mean, which a row of all `-inf` or holding `+inf` gives, an
    infinite or negative one, one above ln(n_experts), a token count that is not a whole number above 0), with
    how many such steps; and each router asked for that the capture marked on every record as read from no token
    (`{"mean": None, "tokens": 0, "called": ...}`): never called, or called on no token. Such a mark on a record
    is otherwise as if the router were absent there. A router judged on some steps and not on others is named too,
    and `steps_not_judged` gives, for each router with any, how many recorded steps from its first appearance it was
    not judged on. `routers_read` counts the routers that had a share judged: above 0 the kind stays `checked`
    (`_PARTIAL_CHECKS`), at 0 it reads `unavailable`, never `not_configured`."""

    def __init__(self, router_sizes: Mapping[str, int], dropped: Iterable[tuple[Any, str]] = ()) -> None:
        self.sizes = dict(router_sizes)
        self.dropped: set[tuple[Any, str]] = set(dropped)
        self.missed_at: dict[str, list[Any]] = {}
        self.series: dict[str, _EntropySeries] = {}
        self.seen = 0
        self.first: dict[str, int] = {}
        self.judged_by: dict[str, int] = {}
        self.attempt: Any = _UNCARRIED
        self.found: dict[str, Any] | None = None
        self.refused: dict[str, tuple[int, str]] = {}
        self.read: set[str] = set()
        self.unsized: dict[str, int] = {}
        self.small: dict[str, int] = {}
        self.idle: dict[str, list[Any]] = {}
        self.unjudged: dict[str, list[int]] = {}
        self.judged = 0

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_RoutingEntropy":
        for record in records:
            place = self.seen
            self.seen += 1
            judged = self._take(record, place)
            step = int(record["step"])
            for name in self.first:
                if name not in judged:
                    at = self.missed_at.setdefault(name, [[], step])
                    if len(at[0]) < ENTROPY_STEPS_SHOWN:
                        at[0].append(step)
                    at[1] = step
        return self

    def _take(self, record: Mapping[str, Any], place: int) -> set[str]:
        """One recorded step: the routers whose share it judged."""
        judged: set[str] = set()
        attempt = record.get("attempt", 0)
        said = record.get("token_entropy_refused")
        if isinstance(said, Mapping):
            for name, reason in said.items():
                self.refused.setdefault(str(name), (int(record["step"]), str(reason)))
            self.dropped.update(_entropy_refusals([record]))
        entropy = record.get("token_entropy")
        if not isinstance(entropy, Mapping) or not entropy:
            return judged
        readable: dict[str, Any] = {}
        for name, entry in entropy.items():
            self.first.setdefault(str(name), place)
            called = _entropy_idle(entry)
            if called is None:
                readable[str(name)] = entry
                continue
            self.idle.setdefault(str(name), [int(record["step"]), set()])[1].add(called)
        if not readable:
            return judged
        if attempt != self.attempt:
            if self.attempt is not _UNCARRIED:
                self.series.clear()
            self.attempt = attempt
        step = int(record["step"])
        confirmed: list[dict[str, Any]] = []
        judged_here = False
        for name, entry in readable.items():
            if (attempt, name) in self.dropped:
                continue
            size = self.sizes.get(name)
            if size is None or size < 2:
                (self.unsized if size is None else self.small).setdefault(name, step)
                continue
            mean = _entropy_mean(entry)
            share = None if mean is None else mean / math.log(size)
            if share is None or share > 1 + ENTROPY_ABOVE:
                counted = self.unjudged.setdefault(name, [0, step])
                counted[0] += 1
                continue
            self.read.add(name)
            judged.add(name)
            self.judged_by[name] = self.judged_by.get(name, 0) + 1
            judged_here = True
            series = self.series.setdefault(name, _EntropySeries())
            gap = place - series.last - 1
            series.last = place
            if len(series.baseline) < ENTROPY_MIN_HISTORY:
                series.baseline.append(share)
                continue
            base = _median(list(series.baseline))
            if not (base > 0 and share <= ENTROPY_COLLAPSE_RATIO * base):
                series.length = 0
                series.baseline.append(share)
                continue
            if series.length and gap > ENTROPY_GAP:
                series.length = 0
            if not series.length:
                series.onset = {"step": step, "share": share, "baseline": base, "earlier": list(series.baseline)}
            series.length += 1
            if series.length == ENTROPY_SUSTAIN:
                onset = series.onset
                confirmed.append({
                    "router": name, "share": onset["share"], "baseline": onset["baseline"],
                    "ratio": onset["share"] / onset["baseline"], "n_experts": size,
                    "baseline_records": len(onset["earlier"]), **robust_score(onset["share"], onset["earlier"]),
                })
        self.judged += judged_here
        if confirmed and self.found is None:
            first = confirmed[0]
            self.found = {
                "kind": "routing_entropy_collapse",
                "step": self.series[first["router"]].onset["step"],
                "confirmed_step": step,
                **first,
                "consecutive": ENTROPY_SUSTAIN,
                "routers": confirmed[:ENTROPY_ROUTERS],
                "routers_total": len(confirmed),
            }
        return judged

    def result(self) -> dict[str, Any] | None:
        return copy.deepcopy(self.found)

    def entry(self) -> dict[str, Any] | None:
        """The `token_entropy` entry of `not_checked`, or None when every router that carried token entropy, and
        every one asked for, was judged on every record."""
        why: dict[str, tuple[int, str]] = {name: (step, f"router {name} is not read: {reason}")
                                           for name, (step, reason) in self.refused.items()}
        for name, step in self.unsized.items():
            why.setdefault(name, (step, f"router {name} carried token entropy but no record gives its number of "
                                        "experts (no moe entry), so its share could not be worked out"))
        for name, step in self.small.items():
            why.setdefault(name, (step, f"router {name} carried token entropy but the run's moe counts give it fewer "
                                        "than two experts, where an entropy says nothing"))
        for name, (count, step) in self.unjudged.items():
            why.setdefault(name, (step, f"router {name}: {count} record{'s' if count != 1 else ''} carried a token "
                                        "entropy that was not a mean entropy over its experts (a finite number from 0 "
                                        "to ln n_experts, over a whole number of tokens), so "
                                        f"{'those steps were' if count != 1 else 'that step was'} not judged"))
        for name, (step, seen) in self.idle.items():
            if name in self.read or name in why:
                continue
            why[name] = (step, f"router {name} was asked for and " + (
                "called, but its forwards were held as possible evaluations (eval mode or no gradients) and none was "
                "counted, on every step recorded" if "held" in seen else
                "called on no token on any step recorded" if "called" in seen else
                "never called in a training step recorded") + ", so its token entropy was not read")
        missed = {name: self.seen - first - self.judged_by.get(name, 0) for name, first in self.first.items()}
        missed = {name: count for name, count in sorted(missed.items()) if count > 0}
        at = {name: {"first": list(self.missed_at[name][0]), "last": self.missed_at[name][1]} for name in missed}
        for name, (step, words) in list(why.items()):
            if name in missed:
                count = missed[name]
                why[name] = (step, f"{words} (not judged, for any cause, on {count} recorded step"
                                   f"{'s' if count != 1 else ''} from its first: {_steps_words(count, at[name])})")
        for name, count in missed.items():
            if name not in why:
                total = self.seen - self.first[name]
                why[name] = (-1, f"router {name} was not judged on {count} of the {total} recorded steps from its "
                                 f"first (absent there, or read from no token), at {_steps_words(count, at[name])}")
        if not why:
            return None
        names = sorted(why)
        steps = [step for step, _ in why.values() if step >= 0]
        return {
            "check": ENTROPY_CHECK,
            "kinds": ["routing_entropy_collapse"],
            "routers": names,
            "routers_read": len(self.read),
            "reason": "; ".join(why[name][1] for name in names),
            **({"step": min(steps)} if steps else {}),
            **({"steps_not_judged": missed, "steps_not_judged_at": at} if missed else {}),
        }


def _top_k_entries(record: Mapping[str, Any]) -> Iterable[tuple[Any, int]]:
    """A record's `moe_top_k` entries the column carries: an integer that is not a bool and fits int32
    (WAVE_AJ_CONTRACT.md, section 1). Any other entry, and a value that is not an object, is absent."""
    given = record.get("moe_top_k")
    if not isinstance(given, Mapping):
        return ()
    return [(name, k) for name, k in given.items() if isinstance(k, int) and not isinstance(k, bool) and -(2**31) <= k < 2**31]


def _router_top_k(records: list[dict[str, Any]], routers: list[str]) -> dict[str, int]:
    """Each router's experts per token at the end of the run: the last `moe_top_k` recorded for it,
    else 1 (the evidence's `top_k`). Each step is judged with the value in force at
    that step (`_MoeSamples`), as Rust judges it (BUG-13).
    An entry the `moe_top_k` column cannot carry (anything but an integer that is not a bool and fits
    int32, WAVE_AJ_CONTRACT.md, section 1) is absent on its record, as Rust never sees it (wave AJ:
    before, `int(k)` raised on text and read 2.0 as 2)."""
    return _top_k_at_end(_LastTopK().feed(records).found, routers)


class _LastTopK:
    """`_router_top_k`'s state: the last `moe_top_k` recorded for each router, fed records in step order."""

    __slots__ = ("found",)

    def __init__(self) -> None:
        self.found: dict[str, int] = {}

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_LastTopK":
        found = self.found
        for record in records:
            for name, k in _top_k_entries(record):
                found[name] = k
        return self


def _top_k_at_end(found: Mapping[str, int], routers: list[str]) -> dict[str, int]:
    """`_router_top_k` from its state's `found`."""
    return {name: found.get(name, 1) for name in routers}


def _jump_overloaded(
    counts: list[int], k: int, diversity: float, window: list[tuple[list[int], int, float]]
) -> list[int]:
    """In a router whose diversity just dropped, the experts that took the extra tokens."""
    if len(window) < OVERLOAD_MIN_HISTORY:
        return []
    if diversity >= DIVERSITY_DROP * _median([d for _, _, d in window]):
        return []
    tokens = sum(counts) / k
    base_tokens = sum(total for _, total, _ in window) / k
    if tokens <= 0 or base_tokens <= 0:
        return []
    overloaded = []
    for expert, count in enumerate(counts, 1):
        base = sum(c[expert - 1] for c, _, _ in window if expert - 1 < len(c)) / base_tokens
        if count / tokens - base >= OVERLOAD_JUMP:
            overloaded.append(expert)
    return overloaded


MOE_SOURCE_WORDS = {
    "requested": "the assignments the router asked for",
    "dispatched": "the dispatched assignments",
    "unknown": "the assignments the model gave; whether a capacity limit was applied before this point is not known",
}


def moe_source(records: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]] | None:
    """Each router's `moe_source` as the capture said it, once (the first record that names the
    router), or None when no record carries the key (a capture from before it)."""
    return _MoeSource().feed(records).result()


class _MoeSource:
    """`moe_source`'s state, fed records in step order."""

    __slots__ = ("found",)

    def __init__(self) -> None:
        self.found: dict[str, dict[str, Any]] = {}

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_MoeSource":
        found = self.found
        for record in records:
            said = record.get("moe_source")
            if not isinstance(said, Mapping):
                continue
            for router, source in said.items():
                if isinstance(source, Mapping) and str(router) not in found:
                    found[str(router)] = {key: source[key] for key in ("form", "point") if key in source}
        return self

    def result(self) -> dict[str, dict[str, Any]] | None:
        return copy.deepcopy(self.found) or None


def moe_source_words(evidence: Mapping[str, Any]) -> dict[str, str]:
    """What a reader says each router's counts are, from the evidence's `moe_source`: by `point`,
    and "the assignments the model gave" with "not known" for any point but `requested` and
    `dispatched`. Empty when the evidence has no `moe_source`: a reader makes no claim."""
    found = evidence.get("moe_source")
    if not isinstance(found, Mapping):
        return {}
    return {str(router): MOE_SOURCE_WORDS.get(source.get("point"), MOE_SOURCE_WORDS["unknown"])  # type: ignore[arg-type]
            for router, source in found.items() if isinstance(source, Mapping)}


def _router_sizes(records: list[dict[str, Any]]) -> dict[str, int]:
    """Each router's largest size, in the order routers first appear with counts the column carries:
    a router whose entry is unreadable on a record (`_router_counts`) takes no layer number there."""
    sizes: dict[str, int] = {}
    for record in records:
        moe = record.get("moe")
        if not isinstance(moe, Mapping):
            continue
        for name, value in moe.items():
            counts = _router_counts(value)
            if counts is None:
                continue
            size = len(counts)
            if name not in sizes or size > sizes[name]:
                sizes[name] = size
    return sizes


MOE_KINDS = ("moe_imbalance", "starved_experts")


def refused_routers_entry(said: "_Said") -> dict[str, Any] | None:
    """The `router` entry of `not_checked`, from the state of `moe_refused` read so far: routers
    the capture refused to count.

    A router whose output cannot be read as expert indices is not counted (capture.py's
    router guard: the first integer tensor's shape, or what an `indices=` function returned
    or raised) and leaves no entry in `moe`, so the MoE rules never see it. The capture says
    so once, under `moe_refused` on the first record it wrote after the refusal. Without this
    entry a run whose only router was refused would read "no MoE incident", which is not "MoE
    checked".

    The capture writes the whole reason after "router NAME is not counted: ": why, and the
    two ways to have it counted for how that router was named, which only the capture knows.
    It is printed as written, so this entry and the session's warning say the same. Records
    from before that carry the why alone and read as before.
    """
    first = said.first
    if not first:
        return None
    names = sorted(first)
    return {
        "check": "router",
        "kinds": list(MOE_KINDS),
        "routers": names,
        "reason": "; ".join(f"router {name} is not counted: {first[name][1]}" for name in names),
        "step": min(step for step, _ in first.values()),
        "steps": {name: first[name][0] for name in names},
    }



class _Said:
    """The first step and reason each name was said under a record's `field` (a map of name to why; for
    `update_not_read`, the first step and the reason as the capture wrote it again with later reasons joined to the
    first, "R1; and from step S: R2": a later text that does not extend the one kept is passed over, as before),
    fed records in step order: the state of the `not_checked` entries `router`, `update_size`,
    `gradients` and `layers`. `read` says whether a record carried a layer, for `layers` only; for `layers` also
    the modules named in `layers=` that the capture watches (`layers_named`, with the step that said so) and every
    module a record carried, so that a named module no record carried is named too (validation finding, Dec 12, 2026)."""

    __slots__ = ("field", "first", "read", "named", "seen")

    def __init__(self, field: str) -> None:
        self.field = field
        self.first: dict[str, tuple[int, str]] = {}
        self.read = False
        self.named: dict[str, int] = {}
        self.seen: set[str] = set()

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_Said":
        first, field, layers = self.first, self.field, self.field == "layers_not_read"
        latest = field == "update_not_read"
        for record in records:
            if layers:
                entries = layer_entries(record)
                self.read = self.read or bool(entries)
                self.seen.update(str(name) for name, _ in entries)
                named = record.get("layers_named")
                if isinstance(named, list):
                    for name in named:
                        self.named.setdefault(str(name), int(record["step"]))
            said = record.get(field)
            if not isinstance(said, Mapping):
                continue
            for name, why in said.items():
                kept = first.setdefault(str(name), (int(record["step"]), str(why)))
                if latest and str(why).startswith(kept[1] + "; and from step "):
                    first[str(name)] = (kept[0], str(why))
        return self

MOE_ROUTING_CHECK = "moe_routing"

NEGATIVE_COUNTS_SHOWN = 8


def routers_refused(records: Iterable[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """The judge's rule for a router whose expert counts hold a negative number (`_NegativeCounts`), for every reader of
    a router's counts outside `RankJudge` (the MCP server's series and its check of an evidence file against the
    records, the run comparison), so that they read a router where the judge does and nowhere else. `records` are a
    rank's records that count (`load_records`); the refusal runs in step order. Gives the records in the order given,
    each refused router's `moe`, `moe_stats` and `moe_top_k` entries taken out from the record whose counts held the
    negative number on (a record changed is a copy, naming the router under `moe_refused` as the judge's does), and
    `{router: {"step", "reason"}}` for each router refused, the reason as `not_checked`'s `router` entry gives it."""
    listed = list(records)
    order = sorted(range(len(listed)), key=lambda i: int(listed[i]["step"]))
    state = _NegativeCounts()
    out = list(listed)
    for place, record in zip(order, state.feed([listed[i] for i in order])):
        out[place] = record
    return out, {name: {"step": step, "reason": f"router {name} is not counted: {why}"}
                 for name, (step, why) in state.refused.items()}


class _NegativeCounts:
    """Routers whose expert counts held a negative number, refused from that record on (Dec 4, 2026; before, `[5, -3]`
    was judged as a sample of 2 tokens and `[5, -5]` read as a router with no tokens). A count of tokens is 0 or more,
    so such counts are not counts: the router is refused by name, as the capture refuses a router it cannot read
    (`moe_refused`), never written or judged as zeros. `feed` takes the records that count, in step order, and gives
    them back with each refused router's `moe`, `moe_stats` and `moe_top_k` entries taken out from the record whose
    counts held the negative number on, as a router the capture refused leaves none; that record also gains the
    router under `moe_refused` with why, which `refused_routers_entry` lists under `not_checked` (`check: "router"`),
    so `moe_imbalance` and `starved_experts` read `unavailable` and the run `degraded`. A record that needs a change is
    copied: the caller's records are never changed. An entry the column cannot carry (`_router_counts`) is no entry,
    as before. The router keeps its place among the routers (a whole-run fact read from every record that counts)
    and its earlier samples; its later samples are `missing`, as for a router the capture refused. The whole-run
    helpers `input_counts` and `routers_not_read_not_checked` read the counts as given (the second keeps its cost of
    one look a record at a router once read); `RankJudge` feeds their states the records this gives back."""

    __slots__ = ("refused",)

    def __init__(self) -> None:
        self.refused: dict[str, tuple[int, str]] = {}

    def feed(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        refused = self.refused
        out: list[dict[str, Any]] = []
        for record in records:
            moe = record.get("moe")
            if not isinstance(moe, Mapping):
                out.append(record)
                continue
            said: dict[str, str] = {}
            for name, value in moe.items():
                if str(name) in refused or not isinstance(value, list):
                    continue
                try:
                    if min(value) >= 0:
                        continue
                except (TypeError, ValueError):
                    continue
                counts = _router_counts(value)
                if counts is None:
                    continue
                step = int(record["step"])
                shown = ", ".join(str(c) for c in counts[:NEGATIVE_COUNTS_SHOWN]) + (
                    ", ..." if len(counts) > NEGATIVE_COUNTS_SHOWN else "")
                said[str(name)] = (f"its expert counts on step {step} hold a negative number ([{shown}]); a count of"
                                   " tokens is 0 or more, so the router is not judged from that step on")
                refused[str(name)] = (step, said[str(name)])
            if not refused or not any(str(name) in refused for name in moe):
                out.append(record)
                continue
            record = dict(record)
            for key in ("moe", "moe_stats", "moe_top_k"):
                entries = record.get(key)
                if isinstance(entries, Mapping):
                    record[key] = {name: value for name, value in entries.items() if str(name) not in refused}
            if said:
                earlier = record.get("moe_refused")
                record["moe_refused"] = {**said, **(earlier if isinstance(earlier, Mapping) else {})}
            out.append(record)
        return out


def routers_not_read_not_checked(records: Iterable[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The `moe_routing` entry of `not_checked` (WAVE_AF_CONTRACT.md, section 8): routers the records
    name whose counts are 0 on every record, so their routing was not read (a capture that counted
    no forward of a training step, as in eval mode under reentrant checkpointing, wrote zeros).

    `{"check": "moe_routing", "kinds": [the two MoE kinds], "routers": [sorted], "reason"}`, or None
    when every router named has a count above 0 on some record. A router with counts on some records
    and zeros on others is read, as before. While some router of the records was read, the kinds
    are judged on it and the entry only names the others (`kind_checks`); with none read they are
    `unavailable`. The server writes the same entry (lane D).

    A router is read on a record when the sum of its counts is above 0, as `_MoeSamples.feed`,
    `input_counts` and Rust's `Moe::row` read it (wave AJ, A2: before, any one count above 0 was
    enough, so `[5, -5]` read as read here and as not read in Rust). An entry the column cannot carry
    (`_router_counts`) names no router on that record (A5)."""
    return routers_not_read_entry(_RoutersRead().feed(records).read)


class _RoutersRead:
    """`routers_not_read_not_checked`'s state: each router named, and whether a sum above 0 was seen."""

    __slots__ = ("read",)

    def __init__(self) -> None:
        self.read: dict[str, bool] = {}

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_RoutersRead":
        read = self.read
        for record in records:
            moe = record.get("moe")
            if not isinstance(moe, Mapping):
                continue
            for name, value in moe.items():
                name = str(name)
                if read.get(name):
                    continue
                total = _router_total(value)
                if total is None:
                    continue
                read[name] = total > 0
        return self


def routers_not_read_entry(read: Mapping[str, bool]) -> dict[str, Any] | None:
    """`routers_not_read_not_checked`'s entry from its state's `read`."""
    names = sorted(name for name, seen in read.items() if not seen)
    if not names:
        return None
    return {
        "check": MOE_ROUTING_CHECK,
        "kinds": list(MOE_KINDS),
        "routers": names,
        "reason": "; ".join(f"router {name} recorded no tokens on any step: its routing was not read" for name in names),
    }


def _diversity_from_counts(counts: list[int], n_experts: int) -> float:
    total = sum(counts)
    if total <= 0 or n_experts <= 0:
        return 0.0
    shares = [c / total for c in counts if c > 0]
    entropy = -math.fsum(s * math.log(s) for s in shares)
    return math.exp(entropy) / n_experts


def _moe_samples(
    records: list[dict[str, Any]],
    router_sizes: Mapping[str, int],
    router_top_k: Mapping[str, int],
    overload_threshold: float,
) -> list[dict[str, Any]]:
    """The per-step MoE samples as the Python rules judge them: one for every record and
    router, with the experts found overloaded or dead there. `_mark_starved` adds the starved
    `router_top_k` is each router's experts per token until a record gives one (`_MoeSamples`)."""
    return _MoeSamples(router_sizes, router_top_k, overload_threshold).feed(records)


class _MoeSamples:
    """`_moe_samples`'s state: each router's history and the samples made so far, fed records in step
    order (`feed`, any number of times), as `_GradSpikes` is (lane AD11). The router sizes, their
    threshold are the run's and fixed for the state: a record that changes any of them changes every
    sample, so a state is not fed past such a change (`_Incremental`).

    Experts per token are judged step by step, as Rust's `Moe::row` judges them (BUG-13): a record's
    `moe_top_k` applies to that record and the later ones, until another changes it. Before any,
    a router's value is `router_top_k`'s (1 when it names none)."""

    def __init__(self, router_sizes: Mapping[str, int], router_top_k: Mapping[str, int], overload_threshold: float) -> None:
        self.router_sizes, self.overload_threshold = router_sizes, overload_threshold
        self.router_top_k = dict(router_top_k)
        self.history: dict[str, list[tuple[list[int], int, float]]] = {name: [] for name in router_sizes}
        self.samples: list[dict[str, Any]] = []
        self.keep = True
        self.flagged = 0
        self.last_flagged: int | None = None
        self.low: dict[str, list[int]] = {}
        self.judged: dict[str, int] = {}

    def traffic_entry(self) -> dict[str, Any] | None:
        """The `imbalance_traffic` entry of `not_checked` (since Dec 13, 2026): each top-1 or top-2 router with a step
        whose share threshold uniform routing would cross more often than the threshold claims
        (`uniform_crossing_chance` above `UNIFORM_CROSSING_LIMIT`, which happens only with few assignments), with how
        many such steps (`steps_not_judged`), the fewest and most assignments among them (`assignments`) and the
        first such step, so `moe_imbalance` is never read as judged clean there. With no step of any router judged,
        the entry names the kind, which reads `unavailable`; while some step was judged, coverage is `partial`, the
        kind stays `checked` and its entry names the routers (`routers_not_judged`), as `starve_traffic` does for
        `starved_experts`. Any entry makes the run `degraded`, as every `not_checked` entry does, even for one short
        step. None when every step was judged."""
        names = sorted(self.low)
        if not names:
            return None
        read = any(self.judged.values())

        def routed(name: str) -> str:
            fewest, most = self.low[name][2], self.low[name][3]
            return f"{fewest} assignments" if fewest == most else f"{fewest} to {most} assignments"

        return {
            "check": IMBALANCE_TRAFFIC_CHECK,
            "coverage": "partial" if read else "none",
            **({} if read else {"kinds": ["moe_imbalance"]}),
            "routers": names,
            "steps_not_judged": {name: self.low[name][0] for name in names},
            "assignments": {name: [self.low[name][2], self.low[name][3]] for name in names},
            "step": min(self.low[name][1] for name in names),
            "reason": "; ".join(
                f"router {name}: {self.low[name][0]} of {self.low[name][0] + self.judged.get(name, 0)} recorded steps"
                f" routed too few assignments ({routed(name)}) for an expert's share to be told from uniform routing:"
                " uniform routing would cross the share threshold more often than the 0.135% its three standard"
                " deviations claim, so imbalance was not judged on them" for name in names),
        }

    def feed(self, records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Make the samples of `records`, keep them, and return them."""
        router_sizes, router_top_k, overload_threshold = self.router_sizes, self.router_top_k, self.overload_threshold
        routers = list(router_sizes)
        history = self.history
        new: list[dict[str, Any]] = []
        for record in sorted(records, key=lambda r: r["step"]):
            step = int(record["step"])
            for name, k in _top_k_entries(record):
                router_top_k[name] = k
            moe = record.get("moe")
            if not isinstance(moe, Mapping):
                moe = {}
            moe_stats = record.get("moe_stats")
            if not isinstance(moe_stats, Mapping):
                moe_stats = {}
            for layer_idx, router_name in enumerate(routers, 1):
                expected_experts = router_sizes[router_name]
                given = _router_counts(moe.get(router_name)) if router_name in moe else None
                if given is None:
                    counts = [0] * expected_experts
                    missing = True
                else:
                    counts = list(given)
                    missing = sum(counts) <= 0
                n_experts = len(counts)
                tokens = sum(counts)
                k = router_top_k.get(router_name, 1)
                share_threshold = effective_overload_threshold(n_experts, tokens, overload_threshold) \
                    if not missing and tokens > 0 else 0.0
                if missing or tokens <= 0:
                    diversity: float | None = None
                    overloaded: list[int] = []
                    dead: list[int] = []
                elif not imbalance_step_judged(n_experts, k, tokens, share_threshold):
                    recorded = _recorded_diversity(moe_stats.get(router_name))
                    diversity = recorded if recorded is not None else _diversity_from_counts(counts, n_experts)
                    overloaded, dead = [], []
                    rule = {"rule": "traffic", "threshold": share_threshold,
                            "chance": uniform_crossing_chance(n_experts, k, tokens, share_threshold)}
                    low = self.low.setdefault(str(router_name), [0, step, tokens, tokens])
                    low[0] += 1
                    low[2], low[3] = min(low[2], tokens), max(low[3], tokens)
                else:
                    self.judged[str(router_name)] = self.judged.get(str(router_name), 0) + 1
                    shares = [c / tokens for c in counts]
                    recorded = _recorded_diversity(moe_stats.get(router_name))
                    diversity = recorded if recorded is not None else _diversity_from_counts(counts, n_experts)
                    window = history[router_name]
                    if k >= 3:
                        overloaded = _jump_overloaded(counts, k, diversity, window)
                        rule: dict[str, Any] = {
                            "rule": "diversity_drop", "drop": DIVERSITY_DROP, "jump": OVERLOAD_JUMP
                        }
                    else:
                        threshold = effective_overload_threshold(n_experts, tokens, overload_threshold)
                        overloaded = [i for i, share in enumerate(shares, 1) if share > threshold]
                        rule = {"rule": "share", "threshold": threshold}
                    zero_experts = [i for i, c in enumerate(counts, 1) if c == 0]
                    dead = (
                        zero_experts
                        if _dead_experts_significant(
                            n_experts, tokens, overloaded, len(zero_experts), diversity
                        )
                        else []
                    )
                    if k >= 3 and len(window) < OVERLOAD_MIN_HISTORY and dead:
                        mean_share = 1.0 / n_experts
                        se_share = math.sqrt(mean_share * (1.0 - mean_share) / tokens)
                        collapse_threshold = max(2.0 * mean_share, mean_share + 3.0 * se_share)
                        if collapse_threshold >= 1.0 / k:
                            collapse_threshold = (mean_share + 1.0 / k) / 2.0
                        overloaded = [
                            i for i, share in enumerate(shares, 1) if share > collapse_threshold
                        ]
                        rule = {"rule": "collapse", "threshold": collapse_threshold}
                    if k >= 3 and not (overloaded or dead):
                        window.append((counts, tokens, diversity))
                        if len(window) > OVERLOAD_WINDOW:
                            window.pop(0)
                sample: dict[str, Any] = {
                    "step": step,
                    "layer": layer_idx,
                    "router": router_name,
                    "routed_tokens": tokens,
                    "counts": counts,
                    "diversity": diversity,
                    "overloaded": overloaded,
                    "dead": dead,
                }
                if missing:
                    sample["missing"] = True
                else:
                    sample["overload_rule"] = rule
                    if tokens > 0 and (overloaded or dead):
                        self.flagged += 1
                        self.last_flagged = step if self.last_flagged is None else max(self.last_flagged, step)
                new.append(sample)
        if self.keep:
            self.samples.extend(new)
        return new


MOE_START_GRACE = 10


def _flagged_sample(sample: Mapping[str, Any]) -> bool:
    return bool(sample.get("overloaded") or sample.get("dead"))


def _name_starting_state(checks: dict[str, dict[str, Any]], starting: list[dict[str, Any]]) -> None:
    """Name the routers still in their starting state (`starting`, as `_RouterStarts.starting`
    finds them) on the `moe_imbalance` entry of `checks`, as `starting_state`, with
    `enough_history` false: a short capture of a router flagged since step 0 reads as checked
    without enough history, not as checked and clean (rules contract, part 3). Not on an entry
    that is `unavailable`, as `parameters_not_judged` is not."""
    check = checks.get("moe_imbalance")
    if starting and isinstance(check, dict) and check.get("value") != "unavailable":
        check["starting_state"] = starting
        check["enough_history"] = False


class _RouterStarts:
    """`first_incident` of a run's samples, and the routers still in their starting state, fed in step order: for
    each router, its first routed sample, how many it has had, the leading run of flagged samples
    while its first is at step 0 (`_leading_start`), the MOE_START_GRACE-th of them, and the first
    flagged sample after that run. `first` gives what `first_incident` gives on every sample fed so far, and
    `starting` the routers flagged on every sample since step 0 and fewer than MOE_START_GRACE of them, so nothing is
    reported for them yet (`{"router", "samples"}` each, in layer order: the `starting_state` of the `moe_imbalance`
    entry of `kind_checks`); `build_evidence` reads them here, and `first_incident` stays for any evidence."""
    def __init__(self) -> None:
        self.routers: dict[Any, list[Any]] = {}

    def feed(self, samples: Iterable[Mapping[str, Any]]) -> None:
        routers = self.routers
        for sample in samples:
            if not (isinstance(sample, Mapping) and not sample.get("missing") and sample.get("routed_tokens", 0) > 0) \
                    or _traffic_low(sample):
                continue
            state = routers.get(sample.get("layer"))
            if state is None:
                state = routers[sample.get("layer")] = [sample, 0, 0, sample["step"] == 0, None, None]
            state[1] += 1
            flagged = _flagged_sample(sample)
            if state[3]:
                if flagged:
                    state[2] += 1
                    if state[2] == MOE_START_GRACE:
                        state[4] = sample
                    continue
                state[3] = False
            if flagged and state[5] is None:
                state[5] = sample

    def _in_order(self) -> list[list[Any]]:
        """The routers in their layer's order, as `_routed_by_router` gives them."""
        return [state for _, state in sorted(
            self.routers.items(), key=lambda item: (0, item[0], "") if isinstance(item[0], int) else (1, 0, repr(item[0])))]

    def first(self) -> dict[str, Any] | None:
        found: list[tuple[int, Any, dict[str, Any]]] = []
        for first, _, leading, _, grace, later in self._in_order():
            if leading >= MOE_START_GRACE:
                reportable = int(grace["step"])
                found.append((reportable, first["layer"], {**first, "since_start": True, "reportable_step": reportable}))
            elif later is not None:
                found.append((int(later["step"]), later["layer"], dict(later)))
        if not found:
            return None
        return copy.deepcopy(min(found, key=lambda item: (item[0], item[1]))[2])

    def starting(self) -> list[dict[str, Any]]:
        return [{"router": first.get("router", f"layer-{first['layer']:02}"), "samples": count}
                for first, count, leading, _, _, _ in self._in_order() if leading == count < MOE_START_GRACE]
