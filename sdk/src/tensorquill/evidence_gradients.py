"""The gradient and update rules: gradient spikes (`detect_grad_spikes`), update spikes with the clip
calls they depend on (`detect_update_spikes`), the parameters that spiked, and the `not_checked` entries for
gradients and updates the capture could not read (`grads_not_read_not_checked`, `update_not_read_entry`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`, `evidence_moe`.
It must not import `evidence`, nor a module after it in the order `evidence.py`'s docstring gives.
"""

from __future__ import annotations

import copy
import math
from collections import deque
from typing import Any, Iterable, Mapping

from . import evidence_system as _ev_system
from . import evidence_common as _ev_common
from . import evidence_moe as _ev_moe


class _Baseline:
    """A parameter's last `window` gradient norms that were not part of an excursion, with
    their lowest value kept beside them: a norm below `factor` times the lowest cannot reach
    `factor` times the median, so most steps need no median at all."""

    __slots__ = ("values", "low", "count", "start", "last_step")

    def __init__(self) -> None:
        self.values: deque[float] = deque()
        self.low = math.inf
        self.count = 0
        self.start: dict[str, Any] | None = None
        self.last_step: int | None = None

    def keep(self, norm: float, window: int) -> None:
        self.values.append(norm)
        if norm < self.low:
            self.low = norm
        if len(self.values) > window and self.values.popleft() <= self.low:
            self.low = min(self.values)


def detect_grad_spikes(
    records: list[dict[str, Any]],
    *,
    factor: float = _ev_common.SPIKE_FACTOR,
    window: int = _ev_common.SPIKE_WINDOW,
    min_history: int = _ev_common.SPIKE_MIN_HISTORY,
    sustain: int = _ev_common.SPIKE_SUSTAIN,
) -> dict[str, Any] | None:
    """Return the first gradient-norm spike and the parameters that spiked most, or None.

    Two rules, and the incident is the first one either of them establishes (the total's,
    when both do on the same record). Once reported it is not replaced or dated again.

    The total: a step whose total gradient norm is at least `factor` times its median over
    the previous `window` recorded steps. Each parameter's norm is then compared with its own
    median over the same window, so the report names where the spike is, not only that the
    total jumped. `rising_since` is the first step in the window at which that parameter was
    already above half the spike factor, which points at where a spike started when it builds
    over several steps.

    One parameter (`"trigger": "parameter"`): a parameter whose own norm stays at least
    `factor` times its own median for `sustain` consecutive training steps, whatever the total
    does. A step with no usable gradient for that parameter ends the run, so high readings at
    steps 10, 20 and 30 are not three in a row. A small parameter cannot move the total (one
    holding 0.2% of it, times 100, moves it 1.02 times), and a single step that high is ordinary
    noise, so the rule asks for it to last; the incident is dated at the first of those steps and
    is established `sustain - 1` steps later, unless the total has spiked by then, in which case
    that incident already names the parameter with `rising_since`. Norms that are part of such an
    excursion stay out of that parameter's median, so an excursion that lasts is still
    measured against what came before it. `grad_norm`, `baseline` and `ratio` are the
    total's at the step the incident is dated at.

    Without per-parameter norms (router-only capture) no parameter is named and only the
    total is judged. The total is the pre-clipping `clip_grad_norm` whenever the run clips,
    since per-parameter norms are read after clipping, and `grad_norm` otherwise.
    """
    key = _ev_common._gradient_key(records)
    state = _GradSpikes(key, factor=factor, window=window, min_history=min_history, sustain=sustain)
    state.feed(records)
    return state.result()


def _window_store(window: int) -> Any:
    """Where a rule keeps the values it reads `[-window:]` of: the last `window` of them (lane AD11:
    the whole run was kept). A `window` below 1 reads a slice that is not a trailing window
    (`values[-0:]` is all of them), so then everything is kept, as before."""
    return deque(maxlen=window) if window > 0 else []


class _GradSpikes:
    """`detect_grad_spikes`'s state, fed records in step order (`feed`, any number of times, each
    batch at or after the steps fed before) and read by `result`. The function feeds every record
    at once; the `--watch` path (`_Incremental`) feeds each look's new records to the state it kept.

    Only what the rules read is kept (lane AD11): the last `window + 1` totals (`baseline` and the
    score read `[-window:]`, and the parameter path's `total_window` the `window` before the
    newest), each parameter's last `window` norms (`_spiking_parameters`), its `_Baseline`, the
    count of totals for `min_history`, and the first 20 spike steps with their count."""

    def __init__(self, key: str, *, factor: float = _ev_common.SPIKE_FACTOR, window: int = _ev_common.SPIKE_WINDOW,
                 min_history: int = _ev_common.SPIKE_MIN_HISTORY, sustain: int = _ev_common.SPIKE_SUSTAIN) -> None:
        self.key, self.factor, self.window, self.min_history, self.sustain = key, factor, window, min_history, sustain
        self.totals: Any = deque(maxlen=window + 1) if window > 0 else []
        self.total_count = 0
        self.per_param: dict[str, Any] = {}
        self.baselines: dict[str, _Baseline] = {}
        self.first: dict[str, Any] | None = None
        self.spike_count = 0
        self.spike_steps: list[int] = []

    def feed(self, records: Iterable[Mapping[str, Any]]) -> None:
        key, factor, window, min_history, sustain = self.key, self.factor, self.window, self.min_history, self.sustain
        per_param, baselines = self.per_param, self.baselines
        for record in sorted(records, key=lambda r: r["step"]):
            step = int(record["step"])
            if record.get("step_skipped") or _ev_system._number(record.get(key)) is None:
                self._span_unjudged(step)
                continue
            total = _ev_system._number(record.get(key))
            totals = list(self.totals)
            baseline = _ev_system._median(totals[-window:]) if self.total_count >= min_history else None
            if baseline is not None and baseline > 0 and total >= factor * baseline:
                self.spike_count += 1
                if len(self.spike_steps) < 20:
                    self.spike_steps.append(step)
                if self.first is None:
                    self.first = {
                        "step": step,
                        "grad_norm": total,
                        "baseline": baseline,
                        "ratio": total / baseline,
                        **_ev_common.robust_score(total, totals[-window:]),
                        "parameters": _spiking_parameters(record, per_param, factor, window),
                    }
            self.totals.append(total)
            self.total_count += 1
            totals.append(total)
            lasted: list[dict[str, Any]] = []
            for name, value in _ev_common._object(record, "grad_norms").items():
                norm = _ev_system._number(value)
                if norm is None:
                    own = baselines.get(name)
                    if own is not None and own.last_step is not None and step == own.last_step + 1:
                        own.last_step = step
                    continue
                past = per_param.get(name)
                if past is None:
                    past = per_param[name] = _window_store(window)
                past.append((step, norm))
                own = baselines.get(name)
                if own is None:
                    own = baselines[name] = _Baseline()
                if len(own.values) >= min_history and norm >= factor * own.low:
                    usual = _ev_system._median(list(own.values))
                    if usual > 0 and norm >= factor * usual:
                        if own.last_step is not None and step != own.last_step + 1:
                            own.count = 0
                        if own.count == 0:
                            own.start = {
                                "step": step, "total": total, "total_baseline": baseline,
                                "total_window": totals[-(window + 1):-1],
                                "parameter": {"name": name, "grad_norm": norm, "baseline": usual,
                                              "ratio": norm / usual, **_ev_common.robust_score(norm, own.values),
                                              "rising_since": step},
                            }
                        own.count += 1
                        own.last_step = step
                        if own.count == sustain and own.start is not None:
                            lasted.append(own.start)
                        continue
                own.count = 0
                own.last_step = step
                own.keep(norm, window)
            if lasted and self.first is None:
                began = min(start["step"] for start in lasted)
                starts = [start for start in lasted if start["step"] == began]
                parameters = sorted((start["parameter"] for start in starts), key=lambda p: (-p["ratio"], p["name"]))
                usual = starts[0]["total_baseline"]
                self.first = {
                    "step": began,
                    "grad_norm": starts[0]["total"],
                    "baseline": usual,
                    "ratio": starts[0]["total"] / usual if usual else None,
                    **(_ev_common.robust_score(starts[0]["total"], starts[0]["total_window"]) if usual else {}),
                    "parameters": parameters[:10],
                    "trigger": "parameter",
                    "sustained": sustain,
                }

    def _span_unjudged(self, step: int) -> None:
        """A step the rule does not judge, when it is the next step, leaves each excursion able to continue."""
        for own in self.baselines.values():
            if own.last_step is not None and step == own.last_step + 1:
                own.last_step = step

    def result(self) -> dict[str, Any] | None:
        """The incident `detect_grad_spikes` returns for the records fed so far, a new copy each time."""
        if self.first is None:
            return None
        return copy.deepcopy({"kind": "grad_spike", **self.first, "spike_count": self.spike_count,
                              "spike_steps": list(self.spike_steps)})


FLAT_TOLERANCE = 2.0 ** -23
"""How small the mean change of `update_spike`'s baseline may be, as a fraction of the update before, for the history to
count as flat: float32's machine epsilon, the spacing of the update sizes the capture writes (`detect_update_spikes`)."""


def detect_update_spikes(
    records: list[dict[str, Any]], *, window: int = _ev_common.UPDATE_WINDOW, alpha: float = _ev_common.UPDATE_ALPHA
) -> dict[str, Any] | None:
    """Return the first jump in the size of the optimizer's update and the parameters whose
    own update moved most, or None.

    Each record's `update_rms` gives the RMS of Adam's update to each parameter. A record is
    compared with the last one before it that could be judged, in the same attempt, and `R` is
    the largest update over the parameters both of them name, on each side (a parameter recorded
    from a later step on is not a jump, L13): `change` is how far `R` moved (either way). Two
    records that share no parameter are not compared. The first `window` changes are not judged.
    After that `baseline` is the mean of the last `window` changes within the limit, and a record
    is flagged when `R` grew and `change > baseline / alpha`: the update that was applied grew by
    more than 1 / alpha (20) times its usual step-to-step change, whatever the gradient norm did. A
    change past the limit stays out of the baseline either way, so a fault that lasts is still
    measured against what came before it; every other change joins it. A fall past the limit is
    not flagged: without the gradient's rise to gate it, every scheduled decay of the learning
    rate (a tenth at a milestone) and every return to normal after a jump would be read as a
    spike, and an update that fell is not one.

    **A flat history** (since Dec 13, 2026). When the baseline is no more than FLAT_TOLERANCE (float32's
    epsilon) times the update before (`was`), and that update is above zero, the history has no spread to
    measure a change against: a constant learning rate under Adam with `betas` of 0 writes the same RMS
    update at every step. The limit is then `was / alpha`, the level itself standing for the usual change,
    so a record is flagged when `R` grew by more than 20 times the level before (to more than 21 times it).
    A rise of a small factor (a step change of the learning rate) stays under the limit and joins the
    baseline, as before. The incident says `flat_history: true`. Before, a zero baseline gave no limit at
    all, and a jump of 100 times after 105 equal updates was passed over while the kind read `checked`
    (the audit of Dec 13, 2026). A history of zero updates (`was` of 0, a parameter not yet trained, a
    learning rate of 0) is not judged by this path: its change joins the baseline as before, and the
    changes after it are judged against that baseline.

    The rule is about the update applied (since Dec 13, 2026). `update_rms` is the RMS of
    `lr * m_hat / (sqrt(v_hat) + eps)`, so a learning rate far too large is seen at its own
    step, and a gradient clipped before the optimizer is seen as the update it gave: a large
    gradient whose update stayed within the bound is `grad_spike`'s to report, not this rule's.
    Before, after Altenbernd et al. (arXiv 2604.00726, eq. 13), a record was flagged only when the
    total gradient norm rose, against `baseline / (alpha * sqrt(rise))`: an update 100 times too
    large on a step whose gradient norm fell was flagged a step late, and a clipped gradient's
    rise before clipping lowered the bound under an ordinary change (the CPU validation campaign
    of Dec 12, 2026, `examples/validate_detectors.py`, rows 04-pos-lr and
    04-confounder-large-grad-clipped). `alpha` and `window` keep their values.

    The incident still says what the gradient did: `grad_norm` and `grad_norm_before` are the
    totals of the two records and `grad_rise` how far it rose (0 when it fell), the pre-clipping
    `clip_grad_norm` whenever the run clips and `grad_norm` otherwise, as for `grad_spike`,
    taken over the parameters both records name where their `grad_norms` differ
    (`_split_totals`). Left out, and never used as the record before: a step the loss scaler
    skipped (the optimizer's state did not move), a record without `update_rms` or without a
    finite total, and values that are not finite. A total that is not finite is `non_finite`'s
    to report, not this rule's.

    `parameters` names up to ten parameters by how far their own RMS update moved from the
    record before, largest first, so the incident says where the jump is. `lr` and `lr_before`
    are the learning rates of the flagged record and of the record it was compared with, each
    only when that record carries `lr`.

    Separately clipped groups (WAVE_AE_CONTRACT.md, section 1): a pair whose totals would be
    split by parameter (`_split_totals`) is not compared when either record says it was clipped
    by more than one `clip_grad_norm_` call (`clip_calls`, `_clip_calls`), since the split
    assumes one call scaled every gradient by one factor. Nothing is flagged on it, its change
    joins no baseline, and its later record is still the record the next is compared with. A
    pair that needs no split is compared as before, whatever its `clip_calls`. The pairs not
    compared are said by `update_spike_not_checked`.
    """
    return _update_spikes_judged(records, window=window, alpha=alpha)[0]


def _clip_calls(record: Mapping[str, Any]) -> int | None:
    """A record's `clip_calls` (WAVE_AE_CONTRACT.md, section 1): the number of `clip_grad_norm_`
    calls of its step when that is a whole number above 1, else None. An absent key means one
    call, or a count that is not known (under `torch.compile`, or a capture written before the
    key); a value that is not a whole number above 1 (1, text, a fraction, a boolean, and a float
    such as 2.0, which the capture never writes) is read as no key."""
    calls = record.get("clip_calls")
    return calls if type(calls) is int and calls > 1 else None


CLIP_GROUPS_REASON = (
    "clipped by more than one clip_grad_norm_ call: the pre-clipping total cannot be split by parameter,"
    " so {n} comparison(s) of update_spike were not made"
)
CLIP_GROUPS_NONE_REASON = (
    "clipped by more than one clip_grad_norm_ call: the pre-clipping total cannot be split by parameter,"
    " so {n} comparison(s) of update_spike were not made; none of the comparisons of update_spike was made, so nothing was judged"
)


def update_spike_not_checked(not_compared: Mapping[str, int] | None) -> dict[str, Any] | None:
    """The `clip_groups` entry of `not_checked` (WAVE_AE_CONTRACT.md, section 1), from what
    `_update_spikes_judged` gives as its second value: `comparisons` the pairs of `update_spike`
    that were not made because either record was clipped by more than one call and the pair
    needed a per-parameter split, `compared` the pairs that were made (those in the first
    `window`, which are not judged, among them), and `step` the later record of the first pair
    not made. None when every pair was made. While `compared` is above zero `update_spike` stays
    `checked` (`_PARTIAL_CHECKS`); at zero it reads `unavailable` with this entry's reason, which
    then says that none was made."""
    if not not_compared:
        return None
    count, compared = int(not_compared["comparisons"]), int(not_compared["compared"])
    reason = (CLIP_GROUPS_REASON if compared else CLIP_GROUPS_NONE_REASON).format(n=count)
    return {"check": "clip_groups", "kinds": ["update_spike"], "comparisons": count, "compared": compared,
            "step": int(not_compared["step"]), "reason": reason}


def _update_spikes_judged(
    records: list[dict[str, Any]], *, window: int = _ev_common.UPDATE_WINDOW, alpha: float = _ev_common.UPDATE_ALPHA
) -> tuple[dict[str, Any] | None, dict[str, int] | None]:
    """`detect_update_spikes`'s incident, and the pairs it did not compare because a split total
    met more than one clip call: `{"comparisons", "step", "compared"}`, with `compared` the pairs
    it did compare, or None when every pair was compared."""
    state = _UpdateSpikes(_ev_common._gradient_key(records), window, alpha)
    return state.feed(sorted(records, key=lambda r: r["step"])).result()


class _UpdateSpikes:
    """`_update_spikes_judged`'s state, fed records in step order with the run's gradient key (a
    whole-run fact, `_gradient_key`). Keeps the record before (its update sizes, norms and learning
    rates), the last `window` changes, the first incident and the first 20 flagged steps."""

    def __init__(self, key: str, window: int = _ev_common.UPDATE_WINDOW, alpha: float = _ev_common.UPDATE_ALPHA) -> None:
        self.key, self.window, self.alpha = key, window, alpha
        self.before: tuple[Any, float, dict[str, float], Mapping[str, Any] | None, list[float] | None,
                           int | None] | None = None
        self.not_compared: dict[str, int] | None = None
        self.compared = 0
        self.recent: deque[float] = deque(maxlen=window)
        self.first: dict[str, Any] | None = None
        self.spike_count, self.spikes = 0, []

    def result(self) -> tuple[dict[str, Any] | None, dict[str, int] | None]:
        not_compared = None if self.not_compared is None else {**self.not_compared, "compared": self.compared}
        if self.first is None:
            return None, not_compared
        return ({"kind": "update_spike", **copy.deepcopy(self.first), "spike_count": self.spike_count,
                 "spike_steps": list(self.spikes)}, not_compared)

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_UpdateSpikes":
        key, window, alpha, recent = self.key, self.window, self.alpha, self.recent
        before = self.before
        for record in records:
            if record.get("step_skipped"):
                continue
            sizes = record.get("update_rms")
            total = _ev_system._number(record.get(key))
            if not isinstance(sizes, Mapping) or total is None:
                continue
            own = {str(name): size for name, size in ((n, _ev_system._number(v)) for n, v in sizes.items()) if size is not None}
            if not own:
                continue
            attempt = record.get("attempt", 0)
            grads = record.get("grad_norms") if isinstance(record.get("grad_norms"), Mapping) else None
            shared = [name for name in own if name in before[2]] if before is not None and before[0] == attempt else []
            calls = _clip_calls(record)
            split = _split_totals(total, grads, before[1], before[3]) if shared else None  # type: ignore[index]
            if shared and split is not None and (calls is not None or before[5] is not None):  # type: ignore[index]
                if self.not_compared is None:
                    self.not_compared = {"comparisons": 0, "step": int(record["step"])}
                self.not_compared["comparisons"] += 1
            elif shared:
                assert before is not None
                self.compared += 1
                largest, was = max(own[name] for name in shared), max(before[2][name] for name in shared)
                now, then = split if split is not None else (total, before[1])
                change, rise = abs(largest - was), max(0.0, now - then)
                if len(recent) < window:
                    recent.append(change)
                else:
                    baseline = math.fsum(recent) / window
                    flat = not baseline > was * FLAT_TOLERANCE and was > 0
                    threshold = was / alpha if flat else baseline / alpha if baseline > 0 else None
                    if threshold is None or change <= threshold:
                        recent.append(change)
                    elif largest > was:
                        step = int(record["step"])
                        self.spike_count += 1
                        if len(self.spikes) < 20:
                            self.spikes.append(step)
                        if self.first is None:
                            moved = sorted(
                                ({"name": name, "update_rms": own[name], "previous": before[2][name],
                                  "change": abs(own[name] - before[2][name])}
                                 for name in shared),
                                key=lambda p: (-p["change"], p["name"]),
                            )
                            lr, lr_before = _ev_common._lr_list(record), before[4]
                            self.first = {
                                "step": step, "update_rms": largest, "previous": was, "change": change,
                                "baseline": baseline, "threshold": threshold, **({"flat_history": True} if flat else {}),
                                "grad_norm": now,
                                "grad_norm_before": then, "grad_rise": rise, "parameters": moved[:10],
                                **({"lr": lr} if lr is not None else {}),
                                **({"lr_before": lr_before} if lr_before is not None else {}),
                            }
            before = (attempt, total, own, grads, _ev_common._lr_list(record), calls)
        if before is not None and before[3] is not None:
            before = (*before[:3], dict(before[3]), *before[4:])
        self.before = before
        return self


def _split_totals(
    total: float, grads: Mapping[str, Any] | None, before: float, grads_before: Mapping[str, Any] | None
) -> tuple[float, float] | None:
    """The gradient totals of two records compared by `update_spike`, over the parameters both
    name (L13): each record's total times the share of its gradient those parameters carry,
    `total * sqrt(shared² / all²)` over its `grad_norms`. For a total that is `grad_norm`, the
    root of the squares of `grad_norms`, that is the shared parameters' own norm; for a
    pre-clipping `clip_grad_norm` it is theirs before clipping, since clipping scales every
    gradient by one factor and the per-parameter norms are read after it.

    None when the whole totals are used: when both records name the same parameters (so no
    record set whose parameters never change is judged otherwise), and when they cannot be
    split: a record without `grad_norms`, a norm there that is not a finite number, no shared
    parameter, or a record whose norms are all 0. A split is a split whatever its factor, 1
    included (a parameter whose norm is 0): whether the pair needs one is read from the records'
    `grad_norms`, not from the numbers it gives."""
    if grads is None or grads_before is None or grads.keys() == grads_before.keys():
        return None
    shared = [name for name in grads if name in grads_before]
    sides = []
    for side, norms in ((total, grads), (before, grads_before)):
        values = [_ev_system._number(v) for v in norms.values()]
        if not shared or any(v is None for v in values):
            return None
        whole = math.fsum(v * v for v in values)
        if whole <= 0:
            return None
        part = math.fsum(norm * norm for norm in (_ev_system._number(norms[name]) for name in shared))
        sides.append(side * math.sqrt(part / whole))
    return sides[0], sides[1]


def update_not_read_entry(said: "_Said") -> dict[str, Any] | None:
    """The `update_size` entry of `not_checked`, from the state of `update_not_read` read so far:
    optimizers whose update size was asked for
    (`init(..., updates=True)`) and could not be read.

    The update size is read from Adam's and AdamW's own state. Any other optimizer, one that
    steps copies of the weights, or a loop whose optimizer hooks are off and that never calls
    `session.record_updates`, leaves no `update_rms`, and the capture says why once, under
    `update_not_read` on the first record it wrote after it knew. Without this entry such a
    run would read "no update spike", which is not "update size checked".
    """
    first = said.first
    if not first:
        return None
    names = sorted(first)
    return {
        "check": "update_size",
        "kinds": ["update_spike"],
        "optimizers": names,
        "reason": "; ".join(f"{name}: {first[name][1]}" for name in names),
        "step": min(step for step, _ in first.values()),
    }


GRADS_NOT_READ_KINDS = ("grad_spike",)
GRADS_NOT_READ_NAMED = "stalled_weights"


def grads_not_read_not_checked(records: Iterable[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The `gradients` entry of `not_checked` (L23): parameters whose gradient could not be read.

    The capture leaves such a gradient out of `grad_norms` on its own (one on `meta`, a nested
    one, or one whose norm raised) and says which parameter, and why, once, under
    `grads_not_read` on the first record it wrote after it knew (`record_grads`). Without this
    entry a kind would read "nothing found" for a parameter that was never looked at. The kinds
    the entry lists (`GRADS_NOT_READ_KINDS`) are `unavailable`; `stalled_weights` stays checked
    and names the parameters it did not judge (`name_gradients_not_judged`); a finding on what
    was read always stands; and the run is `degraded`, as for any entry. A rank's report carries the
    entry as the judge wrote it, and a reader takes it from there (wave AF: no second pass adds this one).
    """
    return grads_not_read_entry(_ev_moe._Said("grads_not_read").feed(records))


def grads_not_read_entry(said: "_Said") -> dict[str, Any] | None:
    """`grads_not_read_not_checked`'s entry from its state."""
    first = said.first
    if not first:
        return None
    names = sorted(first)
    return {
        "check": "gradients",
        "kinds": list(GRADS_NOT_READ_KINDS),
        "parameters": names,
        "reason": "gradient not read for " + "; ".join(f"{name}: {first[name][1]}" for name in names),
        "step": min(step for step, _ in first.values()),
    }


def name_gradients_not_judged(checks: dict[str, dict[str, Any]], not_checked: Iterable[Mapping[str, Any]]) -> None:
    """Name the parameters whose gradient was not read on the `stalled_weights` entry of
    `checks`, as `parameters_not_judged`, when a `gradients` entry of `not_checked` lists them
    and the kind is not itself `unavailable` (STEP_AND_EVIDENCE_CONTRACT.md, section 2)."""
    names = sorted({str(name) for item in not_checked if isinstance(item, Mapping) and item.get("check") == "gradients"
                    for name in item.get("parameters") or ()})
    check = checks.get(GRADS_NOT_READ_NAMED)
    if names and isinstance(check, dict) and check.get("value") != "unavailable":
        check["parameters_not_judged"] = names


def _spiking_parameters(
    record: dict[str, Any],
    per_param: Mapping[str, Iterable[tuple[int, float]]],
    factor: float,
    window: int,
) -> list[dict[str, Any]]:
    found = []
    for name, value in _ev_common._object(record, "grad_norms").items():
        norm = _ev_system._number(value)
        past = list(per_param.get(name, ()))[-window:]
        if norm is None or len(past) < 2:
            continue
        baseline = _ev_system._median([v for _, v in past])
        if baseline <= 0 or norm < factor * baseline:
            continue
        rising = int(record["step"])
        for past_step, past_norm in reversed(past):
            if past_norm >= 0.5 * factor * baseline:
                rising = past_step
            else:
                break
        found.append(
            {"name": name, "grad_norm": norm, "baseline": baseline,
             "ratio": norm / baseline, **_ev_common.robust_score(norm, [v for _, v in past]), "rising_since": rising}
        )
    found.sort(key=lambda p: (p["rising_since"], -p["ratio"]))
    return found[:10]


def _weight_kind(name: str) -> str:
    lowered = name.lower()
    if "embed" in lowered or lowered.endswith(("wte.weight", "wpe.weight")):
        return "embedding"
    if "norm" in lowered or ".ln" in lowered or lowered.startswith("ln"):
        return "norm"
    if lowered.endswith(".bias") or lowered == "bias":
        return "bias"
    return "matrix"
