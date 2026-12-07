"""The measurements beside the incidents: robust trends of the weight norms, gradients, attention and update
sizes (`robust_trend`, `_TrendSeries`), weight jumps, the head logit trends, and the evidence's `measurements`
block (`_Measurements`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`,
`evidence_gradients`, `evidence_activations`. It must not import `evidence`, nor a module after it in the order
`evidence.py`'s docstring gives.
"""

from __future__ import annotations

import bisect
import copy
import math
import statistics
from collections import deque
from typing import Any, Iterable, Mapping

from .evidence_system import _median, _number as _finite
from .evidence_common import ACT_WINDOW, SCORE_MIN_HISTORY, _gradient_key, _weight_check
from .evidence_gradients import _weight_kind
from .evidence_activations import _attention_values


def weight_norm_trends(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Each kind of parameter's float64 norm now, relative to its first recorded norm.

    Numbers only, with no threshold and no incident: steady growth, and shrinkage under
    weight decay, are normal in a healthy run, and a cutoff for "too much" needs real
    failing runs to set (OLMo 2's embedding shrinkage is the case to look for). Parameters
    are grouped by name into embeddings, norms, biases and matrices.

    The first recorded norm is the first weight check of the latest attempt (Dec 2, 2026; the
    first of the run before): the first check after a reload is the new baseline, as for
    `weight_jumps`, since the weights a reload brings are not growth from the first attempt's
    (a ratio of 50 in the case that showed it). So the change since the start of the run is not
    given once a run has resumed. Returns None with fewer than two weight checks in that
    attempt. The records are read as resolved (one row a step), as `weight_jumps` reads them.
    """
    # A weight check as `weight_jumps` counts one (`_weight_check`): a `weight_norms` that is not an
    # object, or holds no norm the column carries, is none, so the last check is the last that holds one.
    rows = sorted(records, key=lambda r: r["step"])
    return _Measurements(_gradient_key(rows)).feed(rows).weight_trends()


TREND_MIN_POINTS = 6  # points a trend needs
MEASUREMENTS_LISTED = 10  # entries a measurement lists
MEASUREMENT_BLOCKS = ("gradient_trend", "attention_trends", "update_trends", "weight_jumps")


def robust_trend(steps: list[int], values: list[float]) -> dict[str, Any] | None:
    """The robust local trend of a series (written again from the description of
    LLM-Training-Debugger's `robust_local_trend`): a line through the median of the first third of
    the values and the median of the last third, each placed at the median of its own step
    numbers, which are the series' actual steps. `growth` is the last third's median over the
    first's, `per_100_steps` the slope over 100 steps as a share of the first. None under
    TREND_MIN_POINTS points, or when the two thirds sit at one step."""
    n = len(values)
    if n < TREND_MIN_POINTS:
        return None
    k = max(1, n // 3)
    try:  # a step is any integer of 0 or more; one past a float's range has no place on a line
        left_step, right_step = _median([float(v) for v in steps[:k]]), _median([float(v) for v in steps[-k:]])
    except OverflowError:
        return None
    left, right = _median(values[:k]), _median(values[-k:])
    if right_step - left_step <= 0:
        return None
    slope = (right - left) / (right_step - left_step)
    return {"points": n, "first_step": steps[0], "last_step": steps[-1], "first": left, "last": right,
            "growth": right / left if left > 0 else None,
            "per_100_steps": 100 * slope / left if left > 0 else None}


def gradient_trend(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The trend of the total gradient norm (gap B4): the pre-clipping `clip_grad_norm` when the
    run clips, `grad_norm` otherwise, as `grad_spike` reads it; a skipped step and a value that
    is not finite are left out. `series` names the norm read. None under TREND_MIN_POINTS."""
    rows = sorted(records, key=lambda r: r["step"])
    return _Measurements(_gradient_key(rows)).feed(rows).gradient_trend()


def attention_trends(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The trend of each attention module's largest logit, probe by probe (gap Q1): `modules`
    with a trend, and `listed`, the MEASUREMENTS_LISTED with the largest `growth`, each with its
    `module`. None when no module has TREND_MIN_POINTS probes."""
    rows = sorted(records, key=lambda r: r["step"])
    return _Measurements(_gradient_key(rows)).feed(rows).attention_trends()


def update_trends(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Each parameter's lowest update against its own earlier ones (gap Q2): `update_rms` over the
    median of the parameter's ACT_WINDOW records before, from SCORE_MIN_HISTORY earlier finite
    values on. `parameters` with an update size, `judged`, and `lowest`: the MEASUREMENTS_LISTED
    whose update fell furthest, each with `name`, `ratio`, `step`, `baseline` and `update_rms`.
    None when no record carries `update_rms` on an update that was applied.

    A skipped update (`step_skipped` true, whoever reported it) is left out: it enters no baseline and
    gives no ratio (wave AJ, A7, the author's decision of Nov 22). A partial skip (`step_skipped_part`)
    is left out whole: the record counts the optimizers the scaler skipped and names none, so no
    parameter's update can be told applied there, and an ambiguous parameter is not judged on that
    step, as `update_spike` reads it (WAVE_AE_CONTRACT.md, section 4)."""
    rows = sorted(records, key=lambda r: r["step"])
    return _Measurements(_gradient_key(rows)).feed(rows).update_trends()


def weight_jumps(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The largest change of each tensor's norm between two consecutive weight checks (gap Q3),
    either way: `checks`, `parameters` compared, and `largest`, the MEASUREMENTS_LISTED largest,
    each with `name`, `ratio`, `step`, `previous_step`, `before` and `after`. None with fewer than
    two weight checks, or no tensor with a positive finite norm at two of them.

    A weight check is a record whose `weight_norms` holds at least one norm the column carries
    (`_weight_check`), as Rust counts the rows (wave AJ, A9: a map of text alone was a check here
    and not in Rust).

    Two checks are compared only within one attempt: the first check after a reload is the new
    baseline, and the change across the reload is no jump (wave AJ, A10, the author's decision of
    Nov 22). `checks` still counts every check. `weight_norm_trends` starts again at a reload too
    (Dec 2, 2026)."""
    rows = sorted(records, key=lambda r: r["step"])
    return _Measurements(_gradient_key(rows)).feed(rows).weight_jumps()


class _TrendSeries:
    """One series of `robust_trend` fed point by point in step order, with its two thirds kept
    sorted (lane 1 of the one-engine work; as the server's `trend_computations` counts it): the trend
    is found again only when the series got a point since the last time, the new points taken into
    the sorted thirds one at a time (`bisect`) when they are few, and the two thirds sorted again
    when they are many or a call before was cut short (`trend`). Keeps one step and one value a
    point. `computations` counts the trends found."""

    __slots__ = ("steps", "values", "low", "high", "start", "end", "made", "computations")

    def __init__(self) -> None:
        self.steps: list[int] = []
        self.values: list[float] = []
        self.low: list[float] = []  # values[:len(low)], sorted: the first third
        self.high: list[float] = []  # values[start:end], sorted: the last third
        self.start = self.end = 0
        self.made: tuple[int, dict[str, Any] | None] | None = (0, None)  # None: a call was cut short
        self.computations = 0

    def add(self, step: int, value: float) -> None:
        self.steps.append(step)
        self.values.append(value)

    def trend(self) -> dict[str, Any] | None:
        """`robust_trend(steps, values)`, the steps being in order."""
        values, steps = self.values, self.steps
        n = len(values)
        made = self.made
        if made is not None and made[0] == n:
            return copy.copy(made[1])
        # Nothing below is kept unless this call ends: an error (`KeyboardInterrupt` too) anywhere after
        # this line leaves `made` None, and the next call sorts the thirds in again from the points.
        self.made = None
        # A call before was cut short, or more than 400 points, or more than an eighth of the series,
        # came since the last call: the thirds are sorted again, one sort each. Measured on an M1 Pro,
        # Nov 30, 2026, random values: taking new points in one at a time costs as much as sorting
        # again at about 300 new points of 6,500 (0.32 ms), 480 of 65,000 (4.0 ms) and 650 of 650,000
        # (52 ms); one at a time, 8,125 new points of 65,000 took 81 ms against 4.6 ms sorted again.
        if made is None or n - made[0] > 400 or 8 * (n - made[0]) > n:
            k = max(1, n // 3)
            self.low, self.high, self.start, self.end = (
                (sorted(values[:k]), sorted(values[n - k:]), n - k, n) if n >= TREND_MIN_POINTS else ([], [], 0, 0))
        self.computations += 1
        found = None
        if n >= TREND_MIN_POINTS:
            k = max(1, n // 3)
            low, high = self.low, self.high
            while len(low) < k:
                bisect.insort(low, values[len(low)])
            while self.end < n:
                bisect.insort(high, values[self.end])
                self.end += 1
            while self.start < n - k:
                del high[bisect.bisect_left(high, values[self.start])]
                self.start += 1
            while self.start > n - k:
                self.start -= 1
                bisect.insort(high, values[self.start])
            try:  # a step is any integer of 0 or more; one past a float's range has no place on a line
                left_step, right_step = _sorted_median(steps, 0, k, float), _sorted_median(steps, n - k, n, float)
            except OverflowError:
                left_step = right_step = 0.0
            left, right = _sorted_median(low, 0, k), _sorted_median(high, 0, k)
            if right_step - left_step > 0:
                slope = (right - left) / (right_step - left_step)
                found = {"points": n, "first_step": steps[0], "last_step": steps[-1], "first": left, "last": right,
                         "growth": right / left if left > 0 else None,
                         "per_100_steps": 100 * slope / left if left > 0 else None}
        self.made = (n, found)
        return copy.copy(found)


def _sorted_median(ordered: list[Any], start: int, end: int, as_number: Any = None) -> float:
    """`_median(ordered[start:end])` of a slice already in order, read without sorting it."""
    size = end - start
    mid = start + size // 2
    pick = as_number or (lambda value: value)
    return pick(ordered[mid]) if size % 2 else (pick(ordered[mid - 1]) + pick(ordered[mid])) / 2


class _Measurements:
    """The four measurements (`blocks`) and the two trends of `weight_norm_trends` and
    `head_logit_trends`, fed records in step order with the run's gradient key (`_gradient_key`).

    Kept: the total gradient norm of each step that has one and each attention module's largest
    logit at each probe (the points of `robust_trend`), each parameter's last update sizes
    (`ACT_WINDOW`) and lowest ratio, each tensor's largest jump, the first and the last weight check's
    norms, and the head numbers' first, latest, lowest and highest."""

    def __init__(self, grad_key: str) -> None:
        self.grad_key = grad_key
        self.gradient = _TrendSeries()
        self.attention: dict[str, _TrendSeries] = {}
        self.past: dict[str, deque[float]] = {}
        self.lowest: dict[str, dict[str, Any]] = {}
        self.checks = 0
        self.first_check: tuple[int, Mapping[str, Any]] | None = None  # the first of the latest attempt
        self.attempt_checks = 0  # weight checks of the latest attempt
        self.last_check: tuple[int, Any, Mapping[str, Any]] | None = None  # step, attempt, norms
        self.best: dict[str, dict[str, Any]] = {}
        self.head_probes = 0
        self.head_read = 0
        self.head_module: Any = None
        self.head_first_step = self.head_latest_step = 0
        self.head_numbers: dict[str, list[Any]] = {}  # name -> [first, latest, lowest, highest, probes]
        self.head_skipped: list[Any] = [0, 0, None]  # probes, first step, first reason
        self.head_overflow: list[int] = [0, 0, 0, 0, 0]  # probes, positions, most, first step, latest step

    def computations(self) -> int:
        """How many trends were found so far (`_TrendSeries.computations`)."""
        return self.gradient.computations + sum(series.computations for series in self.attention.values())

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_Measurements":
        key = self.grad_key
        for record in records:
            step = int(record["step"])
            skipped = record.get("step_skipped")
            if not skipped and (value := _finite(record.get(key))) is not None:
                self.gradient.add(step, value)
            probe = record.get("probe")
            attention = probe.get("attention") if isinstance(probe, Mapping) else None
            if isinstance(attention, Mapping):
                for module, stats in attention.items():
                    _, logit, _ = _attention_values(stats)
                    if logit is not None:
                        self.attention.setdefault(str(module), _TrendSeries()).add(step, logit)
            sizes = record.get("update_rms")
            if isinstance(sizes, Mapping) and not skipped:
                self._update_sizes(step, sizes)
            if _weight_check(record):
                self._weight_check(step, record)
            if isinstance(probe, dict) and "error" not in probe and isinstance(probe.get("head"), dict):
                self._head(step, probe["head"])
        return self

    def _update_sizes(self, step: int, sizes: Mapping[str, Any]) -> None:
        past, lowest = self.past, self.lowest
        for name, value in sizes.items():
            now = _finite(value)
            if now is None:
                continue
            name = str(name)
            earlier = past.get(name)
            if earlier is None:
                earlier = past[name] = deque(maxlen=max(ACT_WINDOW, SCORE_MIN_HISTORY))
            if len(earlier) >= SCORE_MIN_HISTORY:
                base = _median(list(earlier)[-ACT_WINDOW:])
                if base > 0 and (name not in lowest or now / base < lowest[name]["ratio"]):
                    lowest[name] = {"name": name, "ratio": now / base, "step": step, "baseline": base, "update_rms": now}
            earlier.append(now)

    def _weight_check(self, step: int, record: Mapping[str, Any]) -> None:
        norms = record["weight_norms"]
        self.checks += 1
        norms = dict(norms)  # its numbers, not the caller's map
        before = self.last_check
        # A record without `attempt` is attempt 0, as everywhere else here (a store's row of attempt 0 carries none).
        attempt = record.get("attempt", 0)
        if self.first_check is None or (before is not None and before[1] != attempt):
            self.first_check = (step, norms)  # a reload: the trends' baseline starts again here
            self.attempt_checks = 0
        self.attempt_checks += 1
        self.last_check = (step, attempt, norms)
        if before is None or before[1] != attempt:
            return
        best = self.best
        for name, value in norms.items():
            a, b = _finite(before[2].get(name)), _finite(value)
            if a is None or b is None or a <= 0 or b <= 0:
                continue
            ratio = max(b / a, a / b)
            name = str(name)
            if name not in best or ratio > best[name]["ratio"]:
                best[name] = {"name": name, "ratio": ratio, "step": step, "previous_step": before[0], "before": a,
                              "after": b}

    def _head(self, step: int, head: Mapping[str, Any]) -> None:
        self.head_probes += 1
        if "not_read" in head:
            skipped = self.head_skipped
            if not skipped[0]:
                skipped[1], skipped[2] = step, str(head["not_read"])
            skipped[0] += 1
        else:
            if not self.head_read:
                self.head_first_step = step
            self.head_read += 1
            self.head_module, self.head_latest_step = head.get("module"), step
            for name in HEAD_NUMBERS:
                value = _finite(head.get(name))
                if value is None:
                    continue
                kept = self.head_numbers.get(name)
                if kept is None:
                    self.head_numbers[name] = [value, value, value, value, 1]
                else:
                    kept[1], kept[2], kept[3], kept[4] = value, min(kept[2], value), max(kept[3], value), kept[4] + 1
        count = head.get("overflow_positions")
        if isinstance(count, int) and not isinstance(count, bool) and 0 < count < 2**63:
            overflow = self.head_overflow
            if not overflow[0]:
                overflow[3] = step
            overflow[0] += 1
            overflow[1] += count
            overflow[2] = max(overflow[2], count)
            overflow[4] = step

    def blocks(self) -> dict[str, dict[str, Any]]:
        """The four measurements of one rank's records (`MEASUREMENT_BLOCKS`), each only where the records hold
        what it reads."""
        found = {"gradient_trend": self.gradient_trend(), "attention_trends": self.attention_trends(),
                 "update_trends": self.update_trends(), "weight_jumps": self.weight_jumps()}
        return {name: block for name, block in found.items() if block is not None}

    def gradient_trend(self) -> dict[str, Any] | None:
        found = self.gradient.trend()
        return {"series": self.grad_key, **found} if found is not None else None

    def attention_trends(self) -> dict[str, Any] | None:
        found = [{"module": module, **trend} for module, series in self.attention.items()
                 if (trend := series.trend()) is not None]
        if not found:
            return None
        found.sort(key=lambda t: (-(t["growth"] if t["growth"] is not None else -math.inf), t["module"]))
        return {"statistic": "max_logit", "modules": len(found), "listed": found[:MEASUREMENTS_LISTED]}

    def update_trends(self) -> dict[str, Any] | None:
        if not self.past:
            return None
        return {"parameters": len(self.past), "judged": len(self.lowest),
                "lowest": [dict(p) for p in sorted(self.lowest.values(), key=lambda p: (p["ratio"], p["name"]))[
                    :MEASUREMENTS_LISTED]]}

    def weight_jumps(self) -> dict[str, Any] | None:
        if self.checks < 2 or not self.best:
            return None
        return {"checks": self.checks, "parameters": len(self.best),
                "largest": [dict(p) for p in sorted(self.best.values(), key=lambda p: (-p["ratio"], p["name"]))[
                    :MEASUREMENTS_LISTED]]}

    def weight_trends(self) -> dict[str, Any] | None:
        """`weight_norm_trends`."""
        if self.attempt_checks < 2 or self.first_check is None or self.last_check is None:
            return None
        (first_step, first), (last_step, _, last) = self.first_check, self.last_check
        kinds: dict[str, list[tuple[str, float]]] = {}
        for name, norm in last.items():
            base, now = _finite(first.get(name)), _finite(norm)
            if base is None or now is None or base <= 0:
                continue
            kinds.setdefault(_weight_kind(name), []).append((name, now / base))
        if not kinds:
            return None
        summary: dict[str, Any] = {}
        for kind, ratios in sorted(kinds.items()):
            values = sorted(v for _, v in ratios)
            lowest = min(ratios, key=lambda item: item[1])
            highest = max(ratios, key=lambda item: item[1])
            summary[kind] = {
                "parameters": len(ratios),
                # The middle value, or the mean of the two middle ones (lane U7, Nov 19, 2026: the upper one).
                "median_ratio": statistics.median(values),
                "lowest": {"name": lowest[0], "ratio": lowest[1]},
                "highest": {"name": highest[0], "ratio": highest[1]},
            }
        return {"baseline_step": first_step, "latest_step": last_step, "kinds": summary}

    def head_trends(self) -> dict[str, Any] | None:
        """`head_logit_trends`."""
        if not self.head_probes:
            return None
        trends: dict[str, Any] = {"probes": self.head_probes, "read": self.head_read}
        if self.head_read:
            trends.update(module=copy.deepcopy(self.head_module), first_step=self.head_first_step,
                          latest_step=self.head_latest_step)
            trends["numbers"] = {
                name: {"first": kept[0], "latest": kept[1], "lowest": kept[2], "highest": kept[3], "probes": kept[4]}
                for name in HEAD_NUMBERS if (kept := self.head_numbers.get(name)) is not None}
        skipped = self.head_skipped
        if skipped[0]:
            trends["not_read"] = {"probes": skipped[0], "first_step": skipped[1], "reason": skipped[2]}
        overflow = self.head_overflow
        if overflow[0]:
            trends["overflow_positions"] = {
                "probes": overflow[0], "positions": overflow[1], "most": overflow[2],
                "first_step": overflow[3], "latest_step": overflow[4],
            }
        return trends



HEAD_NUMBERS = ("norm", "mean", "log_z", "gap", "gap_relative")


def head_logit_trends(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The probe's language-model head numbers over the run (`probe` records' `head`): for
    each number its first and latest value and the lowest and highest in between.

    Numbers only, with no threshold and no incident. The logit norm grows in healthy AdamW
    runs too (Chen et al., arXiv 2610.38277, p. 2), the mean has drifted both ways in
    published runs, so it is signed and given as values, not ratios, and a cutoff for the
    BF16-to-FP32 `gap` needs real failing runs to set. Probes that did not read the head
    are counted under `not_read` with the first one's step and reason. Returns None when
    no probe carries a `head` entry (no probe, a failed one, or `probe_head=False`).

    `overflow_positions` is there when a probe counted positions whose FP32 logits are finite
    but whose sums overflow (the probe's `overflow_positions`, which leaves them out of the four
    numbers, apart from positions with a NaN or an Inf): how many probes did, how many positions
    in all, the most in one probe, and the first and latest step of one, over every probe that
    has a `head` entry, read or not (C22, Nov 19, 2026; until then the count was in the records
    only, so a number taken over fewer positions than the probe saw did not say so). A count is an
    integer above 0 that is an `i64`, as `data_checks._int` reads one (the author, Nov 27, 2026).
    """
    rows = sorted(records, key=lambda r: r["step"])
    return _Measurements(_gradient_key(rows)).feed(rows).head_trends()
